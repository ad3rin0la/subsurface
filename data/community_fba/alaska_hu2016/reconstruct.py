"""Reconstruct selected original Alaska MAGs from the accession catalog.

Requires Python 3.12, pyrodigal, CarveMe, ReFramed/PySCIPOpt, DIAMOND,
COBRApy and libSBML. CarveMe/BiGG-derived outputs are research-use drafts.
Never identify these original MAGs as sequence-identical Hidalgo bins.
"""
import argparse
import concurrent.futures
import csv
import gzip
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import urllib.request

def fasta_records(path):
    with gzip.open(path, "rb") as stream:
        name, sequence = None, []
        for line in stream:
            if line.startswith(b">"):
                if name is not None:
                    yield name, b"".join(sequence)
                name, sequence = line[1:].split()[0].decode(), []
            else:
                sequence.append(line.strip())
        if name is not None:
            yield name, b"".join(sequence)

def reconstruct(row, work, destination, license_text, timeout, diamond_threads):
    import pyrodigal
    import cobra
    acc = row["accession"]
    work = work / acc
    work.mkdir(parents=True, exist_ok=True)
    genome, proteins, raw = (work / n for n in ("genome.fna.gz", "proteins.faa", "raw.xml"))
    with urllib.request.urlopen(row["genome_url"], timeout=120) as response:
        with genome.open("wb") as handle:
            shutil.copyfileobj(response, handle)
    finder = pyrodigal.GeneFinder(meta=True)
    proteins_count = 0
    with proteins.open("w") as handle:
        for name, seq in fasta_records(genome):
            for gene in finder.find_genes(seq):
                proteins_count += 1
                handle.write(f">{name}_{proteins_count}\n{gene.translate(include_stop=False)}\n")
    if not proteins_count:
        raise ValueError(f"{acc}: no predicted proteins")
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with (work / "carveme.log").open("w") as log:
        subprocess.run([
            "carve", str(proteins), "-o", str(raw), "-u", row["domain"].lower(),
            "--fbc2", "--solver", "scip", f"--diamond-args=--threads {diamond_threads}",
        ], check=True, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=timeout)
    if not raw.exists():
        raise RuntimeError(f"{acc}: CarveMe did not write a model")
    model = cobra.io.read_sbml_model(str(raw))
    model.id = acc.replace(".", "_")
    model.name = f"{row['organism']} {acc} original MAG draft"
    model.notes.update({
        "genbank_assembly": acc, "source_biosample": row["biosample"],
        "source_parent_biosample": row["parent_biosample"],
        "source_project": row["source_bioproject"],
        "qualification": "Original source-project genome; not proven identical to Hidalgo MAG. Research draft.",
        "database_license": license_text.replace("\n", " "),
    })
    norm = work / "normalized.xml"
    cobra.io.write_sbml_model(model, str(norm))
    path = destination / row["source_sample"] / f"{acc}.xml.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(norm.read_bytes(), mtime=0))
    validated, messages = cobra.io.validate_sbml_model(str(path))
    if validated is None or any(items for key, items in messages.items() if "FATAL" in key or "ERROR" in key):
        path.unlink(missing_ok=True)
        raise ValueError(f"{acc}: invalid SBML")
    permissive = validated.optimize()
    with validated:
        for reaction in validated.exchanges:
            reaction.lower_bound = max(0, reaction.lower_bound)
        closed = validated.optimize()
    return {
        "accession": acc, "organism": row["organism"], "source_sample": row["source_sample"],
        "model": str(path.relative_to(destination)), "predicted_proteins": proteins_count,
        "genome_sha256": hashlib.sha256(genome.read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "reactions": len(validated.reactions), "genes": len(validated.genes),
        "source_status": permissive.status, "source_growth": permissive.objective_value,
        "closed_status": closed.status, "closed_growth": closed.objective_value,
        "validation_counts": {key: len(items) for key, items in messages.items()},
    }

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True, help="new output folder, including work/logs")
    selection = p.add_mutually_exclusive_group(required=True)
    selection.add_argument("--sample", help="original sample e.g. K2, SB1")
    selection.add_argument("--accession", nargs="+", help="GenBank assembly accessions")
    selection.add_argument("--all", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--diamond-threads", type=int, default=2)
    p.add_argument("--timeout", type=int, default=900, help="wall time limit per reconstruction (seconds)")
    args = p.parse_args()
    if min(args.workers, args.diamond_threads, args.timeout) < 1:
        p.error("workers, diamond threads and timeout must be positive")
    for cmd in ("diamond", "carve"):
        if not shutil.which(cmd):
            p.error(f"{cmd} is missing from PATH")
    local = Path(__file__).resolve().parent
    with (local / "assembly_catalog.csv").open() as handle:
        catalog = list(csv.DictReader(handle))
    chosen = [r for r in catalog if args.all or r["accession"] in (args.accession or []) or r["source_sample"] == args.sample]
    if not chosen or args.accession and {r["accession"] for r in chosen} != set(args.accession):
        p.error("no matching accession(s) or sample in catalog")
    args.output.mkdir(parents=True, exist_ok=False)
    work = args.output / "_work"
    work.mkdir()
    license_text = (local / "BIGG_LICENSE.txt").read_text()
    (args.output / "BIGG_LICENSE.txt").write_text(license_text)
    logging.getLogger("cobra").setLevel(logging.ERROR)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        calls = {pool.submit(reconstruct, r, work, args.output, license_text, args.timeout, args.diamond_threads): r for r in chosen}
        for call in concurrent.futures.as_completed(calls):
            try:
                result = call.result()
            except Exception as err:
                result = {"accession": calls[call]["accession"], "error": str(err)}
            results.append(result)
            print(json.dumps(result), flush=True)
    (args.output / "reconstruction_results.json").write_text(json.dumps(results, indent=2) + "\n")
    return 1 if any("error" in r for r in results) else 0

if __name__ == "__main__":
    raise SystemExit(main())
