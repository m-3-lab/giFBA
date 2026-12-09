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


## Genome-scale Metabolic Models (GEMs)
GEMs will be sourced from the AGORA2 database. A symlink is provided locally at `~/AGORA_All_Models/` or on the VACC at `/gpfs2/scratch/rdsiegel/agora2_shared/`. 



