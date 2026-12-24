# Alaska source-project MAGs (Hu et al.)

The 2021 Hidalgo et al. oil reservoir meta-analysis lists 17 NCBI **BioSample** accessions in Supplementary Table S1, not 148 MAG-specific genome accessions. NCBI SRA queries resolved them to 18 runs across six BioProjects (including two runs for Qinghai), with 150.924 Gbp and approximately 82.061 decimal GB of SRA-reported archived sizes as queried on 2026-12-24. The archive size may differ from the paper's reported data volume.

NCBI Assembly queries across those six projects returned **80 assemblies**, all in the Alaska source project [PRJNA278302](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA278302): six whole-community metagenome assemblies and **74 deposited individual genome bins (58 bacterial, 16 archaeal)**. Each bin's BioSample was resolved to the source material identifier (parent metagenome BioSample), not inferred solely from taxonomy.

These are genuine original Hu et al. source-project MAGs. The 2021 study reassembled and rebinned the source reads, so they cannot be claimed to be the exact 2021 MAGs without bin-sequence comparison.

## Files

- `hidalgo_source_runs.csv`: BioSample → BioProject → SRA Run crosswalk for all 17 source samples.
- `whole_metagenome_assemblies.csv`: six assembled metagenomes, not individual genomes.
- `assembly_catalog.csv`: 74 individual bin assembly accessions, taxonomy, originating samples and runs, source BioSamples and direct genome FASTA URLs.
- `hidalgo_species_reference_crosswalk.csv`: 11 Hidalgo species labels containing accession digits matching a source-project assembly. Evidence of a taxonomic reference, **not** proof of MAG identity.

The first reconstruction batch targets all 11 bins from sample K2 (Kuparuk formation, 47–70 °C as listed in the Hidalgo supplementary table), plus two SB1 methanogens as separate comparison models; see catalog status. No arbitrary cross-reservoir co-occurrence is assumed.

Sources: Hidalgo et al. (2021), [DOI 10.3390/microorganisms9091812](https://doi.org/10.3390/microorganisms9091812), Supplementary Tables S1 and S4; Hu et al. source BioProject PRJNA278302; NCBI E-utilities SRA, Assembly, and BioSample records. 

## Reconstructed SBML first batch (December 2026)

- 11/13 requested outputs successfully reconstructed and independently validated: 9 from K2, 2 from SB1. Two K2 assemblies (GCA_001508095.1 and GCA_001508125.1) exceeded the 280-second reconstruction timeout and have been catalogued, **not** represented by substitute genomes.
- `model_manifest.csv` records per-model source accession, BioSample, parent sample, SHA-256 hashes, reaction counts, gene counts, actual solver outcomes and validation statistics. `K2/` and `SB1/` contain normalized compressed SBML-FBC draft models.
- Method: Pyrodigal 3.7.1 metagenomic gene calling; CarveMe 1.6.6 domain-specific bacterial or archaeal universe, DIAMOND 2.1.11, SCIP, COBRApy 0.32.1 read/write normalization. No additional medium gapfilling was requested. These are BiGG-derived research-use drafts; copies retain the full license notice in the SBML notes and `BIGG_LICENSE.txt`. Commercial use requires permission from UCSD.
- All 11 models validate with zero SBML/COBRA errors or reported warnings, optimize under permissive source bounds, and have absolute biomass flux < 1e-8 when exchange uptake is closed. Per-model internal balance flags of 356–552 require further curation. None have been calibrated for an actual reservoir medium, gas yields, pressure, temperature or salinity.

### Same-sample K2 community smoke test
Three actual K2 source-project MAGs (Petrotoga mobilis, Pseudothermotoga lettingae and Archaeoglobus fulgidus) were loaded into N2Bio. Direct mixing of the archaeal and bacterial universes correctly rejected incompatible extracellular riboflavin formulae. The smoke-test script isolates that conflicting metabolite into organism-specific external pools, leaving common H2 and other compatible metabolites shared; it does not change the model files or silently alter chemical identities.

The smoke test produced an optimal LP with **6,942 reactions and 428 external pools** using artificial permissive exchange bounds with oxygen uptake closed. This is a numerical software check only, not evidence of a real rate or proof of thermodynamic or elemental balance. The complete K2 community has not been validated. In a scientific simulation, reconcile metabolite identities and protonation states, supply a defensible medium and biomass constraints, and avoid combining organisms from different samples without a justified scenario.

Run from the repository root:

```sh
PYTHONPATH=. python data/community_fba/alaska_hu2016/smoke_test.py
```

`reconstruct.py` provides a reusable accession-driven CLI to target any individual available original MAG, source sample or all 74 assemblies. It uses the same reconstruction and normalization approach; the packaged CLI help has been checked, while the first-batch models were generated and validated using an equivalent batch workflow.

Example (requires Python dependencies and DIAMOND on PATH, creates a fresh output directory):

```sh
python data/community_fba/alaska_hu2016/reconstruct.py --sample K2 --output k2_rebuild --workers 4 --timeout 900
```
