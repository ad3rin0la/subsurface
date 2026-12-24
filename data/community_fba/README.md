# Petroleum-reservoir community FBA model collection

This is a **research-only draft data collection**, not a calibrated reservoir
model. SBML-FBC v2 (Level 3 Version 1), gzip-compressed. Keep this data separate
from the proprietary simulation software. The BiGG-derived Filicudi models
carry the full BiGG notice in the SBML notes and in
`filicudi/BIGG_LICENSE.txt`. BiGG permits educational, research and non-profit
redistribution; commercial use requires contacting UCSD. See the notice before
using for company/commercial products.

## Source 1 — Filicudi (actual MAG-derived drafts)

Plewka et al. (2025), *Metagenomic analysis of pristine oil sheds new light on
the global distribution of microbial genetic repertoire in hydrocarbon-associated
ecosystems*, microLife 6: uqae027.
https://doi.org/10.1093/femsml/uqae027.
NCBI BioProject https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1147926/
and Supplementary Tables S3/S4.

The study describes 15 bacterial genome bins and two fungal bins.
12 bacterial assemblies were confirmed by matching the paper's BioSample
accessions to the GenBank assembly records in PRJNA1147926 and downloaded.
Three bacterial BioSamples (SAMN43175135, SAMN43175139, SAMN43175145) did
not yield public assembly/nuccore records in our queries; the two fungal
bins were not reconstructed because a bacterial reaction universe is not
appropriate for fungi. The paper's taxonomy is retained separately from
the current NCBI organism labels. Distinct bins of the same species are
distinct models, not technical duplicates.

- `filicudi_mag_catalog.csv`: paper Table S4 with accession and availability flags.
- `filicudi_fungal_catalog.csv`: paper Table S3 with exclusion flag.
- `filicudi/manifest.csv`: genome URLs, SHA-256 hashes, completeness,
  contamination, SBML validation, reaction/gene counts and smoke-test outcomes.
- `filicudi/GCA_*.xml.gz`: 12 draft models derived from actual MAG assemblies,
  not SBML files published by Plewka et al.

### Reconstruction and validation

Downloaded the assembly nucleotide FASTA directly from NCBI, predicted CDS
using Pyrodigal 3.7.1 in metagenomic mode, reconstructed using CarveMe 1.6.6
(default bacterial universe, DIAMOND 2.1.11, SCIP via ReFramed 1.6.0 /
PySCIPOpt 6.3.0). No additional medium gapfilling was requested. CarveMe's
internal reaction-selection procedure can admit reactions without gene support.
CarveMe's SBML external boundary species are explicitly normalized by COBRApy
0.32.1 read/write. This retains model annotations, adds missing exchange
reactions where required by COBRApy, and encodes explicit FBC bounds. The
manifest records the added count. All files use the NCBI assembly as model ID.

All 12 pass COBRApy SBML validation without SBML/COBRA errors or warnings,
optimize under their original permissive exchange bounds, and have no
positive biomass objective with all exchange uptake closed. This is a file
and LP integrity test, not a physiology test. The manifest counts internal
reactions flagged by COBRApy's elemental/charge check; generic metabolites,
missing formulas and/or chemical imbalances require curation. Exchange
presence is NOT pathway evidence (e.g. H2 or N2 exchange does not establish
hydrogen generation or nitrogen fixation). No quantitative oil, methane,
N2, H2, salinity, or temperature response has been validated. Raw high open-
medium objectives are not realistic growth rates. No experimental abundance
data is encoded.

CarveMe reference: Machado et al., *Fast automated reconstruction of
genome-scale metabolic models for microbial species and communities*,
Nucleic Acids Research 2018, https://doi.org/10.1093/nar/gky537.
BiGG: King et al., https://doi.org/10.1093/nar/gkv1049;
license: https://bigg.ucsd.edu/license.

## Source 2 — Hidalgo et al. (2021), global reservoir survey

Hidalgo, Sierra-Garcia, Zafra and de Oliveira, *Genome-Resolved Meta-Analysis
of the Microbiome in Oil Reservoirs Worldwide*, Microorganisms 9:1812.
https://doi.org/10.3390/microorganisms9091812.
Supplement archive: https://www.mdpi.com/article/10.3390/microorganisms9091812/s1

- `hidalgo2021_samples.csv`: 17 source metagenome BioSamples from Table S1.
- `hidalgo2021_mag_catalog.csv`: 148 MAGs (110 bacterial and 38 archaeal)
  from Table S4, including lineage, quality, binning method and reservoir.

These 148 entries are **metadata only**. Table S4 has local MAG IDs but no
individual assembly accession or bin sequence. The source archive contains
figures and tables, not bin FASTAs or SBML. Obtaining the authors' bin FASTAs
or reproducing their metagenome assembly/binning is needed for exact GEMs.
Do not replace MAG IDs with a near-species genome and present it as an exact
MAG. Catalog CSVs are reformatted and selected from the published supplements
with attribution to the original authors.

### Same-species reference methanogen (not a Hidalgo MAG)

`reference_models/` contains a separately published and BioStudies CC0
reference strain model, iMTD22IC of *Methanothermobacter thermautotrophicus*
ΔH, MODEL2211290001. Hidalgo lists this species for MAG9 and MAG59. This
model is useful for representing a potential competing hydrogenotrophic
methanogen, but is not either of those reservoir strains.

- Original unbound published SBML, compressed without modification.
- Community variant: removes biomass export/transport and makes BIOMASS_DH
  an intracellular biomass sink with equivalent optimum under the source
  bounds. Original kept for comparison.
- `reference_models/manifest.json`: download URL, source ID, license, hashes
  and validation results.

Source: Casini et al. (2023), *An integrated systems biology approach reveals
differences in formate metabolism in the genus Methanothermobacter*,
https://pmc.ncbi.nlm.nih.gov/articles/PMC10579436/; BioStudies:
https://www.ebi.ac.uk/biostudies/studies/MODEL2211290001.

Before combining reference organisms with the bacterial models, reconcile
metabolite formula/charge disagreements: some iMTD22IC IDs for sulfide,
ammonium and CO use different protonation conventions. The existing N2Bio
community builder intentionally rejects inconsistent formula or charge
when mapping to the same pool. The reference GEM is independently
validated, not certified to merge with every Filicudi draft.

## N2Bio usage

From the repository root with COBRApy/libSBML installed:

```python
from pathlib import Path
from n2bio.fba.community import load_sbml_organism, build_community_model, solve_community

root = Path("data/community_fba/filicudi")
members = [
    load_sbml_organism(root / "GCA_041424115.1.xml.gz"),
    load_sbml_organism(root / "GCA_041424155.1.xml.gz"),
]
# Explicitly specify the medium with actual measured reservoir constraints.
# Without a medium, environmental uptake is closed.
community = build_community_model(members, medium={})
result = solve_community(community)
```

`python data/community_fba/smoke_test.py` exercises a two-member
shared-pool LP under an artificial anoxic rich medium. This is a software
test only, not a predicted reservoir consortium.

Priority MAGs in the global survey for future exact reconstruction:
MAG164 (*Thermotoga petrophila*), MAG10 (*Petrotoga sibirica*),
MAG87 (*Pseudothermotoga*), MAG59 (*Methanothermobacter thermautotrophicus*),
MAG157 (*Methanothermococcus thermolithotrophicus*), MAG170
(*Thermodesulfovibrio aggregans*), and high-quality acetoclastic methanogens
MAG16/MAG121/MAG143. They cover candidate fermenters, hydrogen sinks and
sulfate reduction. These guild assignments are hypotheses for screening,
not pathway-level validation. Curate hydrocarbon activation, respiratory
electron acceptors, nitrogen fixation, biomass, maintenance, and H2 uptake
before coupling to the reservoir simulator.

## Accession-resolved original Alaska MAGs

Follow-up NCBI BioSample/BioProject queries found 74 individual assemblies in the Alaska source project PRJNA278302, including 11 GTDB-style numeric species references in the Hidalgo MAG catalog. See [alaska_hu2016/](alaska_hu2016/) for the source run and assembly crosswalks and 11 actual source-project MAG-derived research draft SBML files. These original Hu et al. bins are not claimed to be the exact Hidalgo re-binned MAGs.
