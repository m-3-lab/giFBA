# Experimental Validation of giFBA

This subdirectory explores implementation of the same MICOM validation from the [SCFA Prediction with MICOM Paper](https://www.nature.com/articles/s41564-024-01728-4). Specifically re-capitulating the analysis done to generate Figure 2. 

## Data

Data for the experimental validation of in vitro cultures comes from [Clark et. al. (2021)](https://github.com/RyanLincolnClark/DesignSyntheticGutMicrobiomeAssemblyFunction/tree/main). Data/experimental results are given in the `commonfiles/` directory. 



## Media COmposition

Media composition is described in [Clark et. al. (2021)](https://github.com/RyanLincolnClark/DesignSyntheticGutMicrobiomeAssemblyFunction/tree/main), but the files used is referenced from the [MICOM experimental Validation Paper Code](https://github.com/Gibbons-Lab/scfa_predictions/tree/main) under `media/DM38.csv`. 

Almost all GEMs for the 25 listed bacteria do not grow on this media. The union of minimal media (flux bounds replaced by the maximum) is used, as calculated by the giFBA minimal media. The `generate_min_med.ipynb` generates a minimal media that is sufficient for all 25 microbes to grow to at least `0.1 mmol/(g_i * hr)`. This media will be used for every community simulation regardless of MCMM technique used. 

## Modeling Techniques Comparison

2 comparisons will be done, comparing genus-level models and species-level models. Each taxa-level GEM will be generated using the combination of all GEMs at or below the specified taxa level. 

Each comparison will compare predictions from MICOM and giFBA. Accuracy will be reported with R2 scores, similar to the reference paper. 


## Community Tables and Pooled Models

`build_community_dataframes.ipynb` turns the Clark et al. master table (`data/2020_02_28_MasterDF.csv`) into the inputs for both techniques. It needs `data/invitro_original.csv` from the [MICOM paper repository](https://github.com/Gibbons-Lab/scfa_predictions/tree/main/data/raw_data) and `AGORA2_info.csv` from the AGORA2 folder.

- `communities_species.csv` and `communities_genus.csv`: one row per culture and member, abundances renormalized over the inoculated species (26, HB included).
- `community_measurements.csv`: OD and SCFAs per culture, with `micom_sample_id` and `in_micom_paper` to match the MICOM paper's samples (1577 of 1590).
- `agora2_manifest_species.csv` and `agora2_manifest_genus.csv`: every AGORA2 strain pooled into each species or genus model.
- With `BUILD_MODELS = True`, MICOM's `build_database` writes the merged models to `data/models_species/` and `data/models_genus/`. Run it on the VACC or with enough RAM; the *Bacteroides* genus model pools 212 strains.

`community_inputs(sample_id, rank)` returns one culture's model IDs, files and abundances for `gifbaObject` or `utils.prep_micom_cfba`.

## Running the Comparison on the VACC

`vacc_scripts/VACC_simulate.py` simulates every culture with giFBA or MICOM at the species or genus rank. Both methods use the merged models in `data/models_<rank>/`, `DM38_min_medium.csv`, and the MICOM paper's 0.001 abundance cutoff. MICOM uses the paper's settings (tradeoff 0.7, default `minimal imports` strategy); giFBA runs pFBA with the relaxation solver for up to 100 iterations. Each culture yields acetate, butyrate, lactate and succinate rates per gram of community biomass: `production` (secretion summed over members, same as `micom.measures.production_rates`) and `net`.

1. Copy all of `data/` to the same place in the VACC clone (it is not version controlled): the community and measurement CSVs, `DM38_min_medium.csv`, and `models_species/` and `models_genus/`.
2. From `vacc_scripts/`, submit all four runs as 100-task arrays: `bash submit_all.sh 100`. MICOM's per-culture community models go to `/gpfs2/scratch/$USER/gifba_invitro_work` (override with `WORK_DIR`).
3. Each task appends to `results/<method>_<rank>/task_NNNN.csv` (plus `_growth.csv` with member growth rates) as it goes. Rerunning `submit_all.sh` skips finished cultures, so it also resumes tasks that hit the time limit.
4. Once the runs are done, `python compare_results.py` writes `results/predictions.csv` and `results/summary_stats.csv` with Pearson r, r² and Spearman ρ against measured mM/OD, split into low (1-5) and high (10+) richness like Figure 2. Add `--paper-only` to score only the MICOM paper's 1577 cultures.

For a quick check before submitting: `python vacc_scripts/VACC_simulate.py --method gifba --rank genus --samples S0012 S0015`.

## Genome-scale Metabolic Models (GEMs)
GEMs will be sourced from the AGORA2 database. A symlink is provided locally at `~/AGORA_All_Models/` or on the VACC at `/gpfs2/scratch/rdsiegel/agora2_shared/`. 



