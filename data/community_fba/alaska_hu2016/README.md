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
