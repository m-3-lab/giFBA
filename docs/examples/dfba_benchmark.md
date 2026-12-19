# dFBA Benchmark: Clamped-Biomass Dynamic FBA

Code, data and analysis live in
[`Examples/2_real_models/4_dfba_benchmark/`](https://github.com/m-3-lab/giFBA/tree/main/Examples/2_real_models/4_dfba_benchmark).

This directory aims to compare how giFBA compared to dFBA, as giFBA is a steady state method for emergent metabolic interactions from dynamic FBA - when held at a constant relative abundance. This directory benchmarks several factors for the following purposes:

- Defining when giFBA is analogous to dynamic FBA
- Understanding what dFBA hyper-parameters best match giFBA
- Benchmarking efficiency differences in giFBA vs dFBA

## Layout

```
4_dfba_benchmark
 ┣ 4_*.ipynb                  Analysis notebooks
 ┣ process_results.py         Raw JSON (from HPC runs) -> processed CSVs
 ┣ benchmark_analysis_utils.py # Utils for seamlessly plotting and reviewing results
 ┣ vacc_scripts/              Cluster scripts that ran the simulations
 ┗ data/
   ┣ AH_BI/, N_orgs/          Processed tables (csv, pkl)
   ┗ raw/                     Zipped raw results
```

Requires plotly, seaborn, tol_colors and matplotlib on top of `gifba`.

## Experiments

This directory was used to simulate multiple configurations:

- AH BI only communities - This community showed a curious interaction so exploration was done as a baseline for the method before implementation on communities with more models. Models simulated using a glucose-limited media. 
- N_orgs comparing communities with 1-10 models to benchmark efficiency and identify dfba parameters which affect equivalence with giFBA.

## Results

The simulations were run on the UVM VACC with the scripts in `vacc_scripts/`, which write one JSON file per run. Those results are zipped in `data/raw/` (`Benchmark_AH_BI.zip`, `Benchmark_N_orgs.zip`); unzip them in place to reprocess (`unzip data/raw/Benchmark_AH_BI.zip -d data/raw/`). The unzipped folders are gitignored. The VACC scripts write to a relative `Benchmark_*` folder on the cluster, so their paths are not tied to this layout.

Each result stores the following information:

- Number of organisms
- List of Model Names of each GEM in the community
- List of Relative abundances of each GEM in the community 
- y0_factor: Since media is stored as a flux, this defines how much each media component's concentration is scaled up/down from the original magnitude of flux - this only affects metabolites in the media, components not present in the base media remain 0. This hyperparameter was only implemented for the AH BI community.
- y0_offset: This is a flat value used to offset the concentrations calculated. This amount is added to the media component's concentration only if it is present in the base media. This hyperparameter was only implemented for the AH BI community.
- Sum_N_rxns: Sum of the length of all the reactions in the community (ignoring duplicates across organisms) as an analogue for the complexity of each community
- Sum_N_mets: Same as the reactions, but summed across the metabolites
- vmax and km: michaelis menten kinetics values. Each metabolite is assumed to have exactly these same identical constants. 
- solver_method: the chosen method for solving the dfba simulation, using scipy `solve_ivp`. May be either "BDF" or "RK45" to understand which solver may be faster.
- early_stop_window and early_stop_tol: dfba is considered converged once the concentrations are linear over time. This is done by running a linear regression after each time step. The window defines the number of points used for the regressor. The stop tolerance defines the threshold for the sum of squared residuals in order to be considered sufficiently linear. When a model is considered linear, the dfba simulation is halted.
- model_solver: generally listed as "glpk". This tracks what solver is used to solve each LP in the GEMs. "glpk" is slower, but used since gurobi implements limits on the number of parallel simulations allowed. 
- gifba_solve_time and dfba_solve_time: The wall clock time required to solve the respective simulation types. This is stored only after the simulation converges/completes. 
- gifba_pfba_calls and dfba_pfba_calls: The number of times pfba is solved (each technique simulates each organism at least 1 time per iteration/time step). This is a stronger display of efficiency compared to wall clock time, due to wall clock time's dependence on the computer
- dfba_status: logs the current number of pfba calls while dfba is simulating. This is kept in case the method times out on the UVM VACC, then the number of calls can still be recorded and used - the wall clock time will simply be replaced with the timeout length in analyses (24 hrs)
- error: this is in case a simulation fails for development purposes to see why it failed - other lines may be added in this case, but primarily for development only
- status: this logs the status of the simulation for tracking where the simulations are at each time step. This will match dfba_status during dfba runs, but will state if params are loaded, models are loaded, if gifba was simulated, etc. Generally ignorable
- gifba_fluxes & dfba_fluxes: a dataframe turned to a dict (for json compatibility) for the flux of each reaction in each microbe for the respective method. This is used to compare accuracy

Runs from the checkpointing scripts (the `*_OCfix_12152026` reruns onward) also store:

- min_media: the minimal medium giFBA derived from `media` with `find_min_medium` (negative = uptake).
- base_env_fluxes: the starting environment $f_0$ over every community exchange (positive = uptake). dFBA's initial concentrations and fixed media inflow come from it, so a dFBA-only rerun needs no giFBA solve.
- dfba_base_env_fluxes: the `base_env_fluxes` the stored dFBA result actually used.
- dfba_stale: True when a giFBA rerun derived a different base medium than the stored dFBA used. The run's status is then `dfba_stale`, which the analysis drops until dFBA is re-run.
- gifba_oc_caps, gifba_oc_lifts, gifba_oc_refills: how many overconsumption corrections of each kind giFBA made, over all iterations.
- gifba_oc_unresolved: metabolites that hit `oc_max_reruns` in some iteration (giFBA warned and kept their cap).
- gifba_oc_max_reruns, gifba_oc_log: the per-metabolite re-run limit and every correction (`gifbaObject.oc_log`). The log stays in the raw JSON only.
- gifba_oc_rounding, gifba_growth_min_obj: the rounding places and minimum growth giFBA ran with (runs from 2026-12-19 onward), so results stay interpretable if those defaults change.
- stage_history: one entry per job that worked on the run: stage, SLURM job ID, start and end time, final status, and the gifba version, install source and commit.

## Running on the VACC

`vacc_scripts/` holds everything a cluster run needs:

| file | role |
|---|---|
| `VACC_Benchmark_AH_BI.py` | AH/BI pair experiment |
| `VACC_Benchmark_dfba_N_orgs.py` | 1-10 member Monte Carlo experiment |
| `benchmark_checkpoint.py` | run selection, checkpoint I/O and provenance (imported by both), and a status tool |
| `VACC_Benchmark.sbatch` | SLURM array submit script; `EXPERIMENT=AH_BI` or `EXPERIMENT=N_orgs` picks the script |

Each run is one JSON log, `<output-dir>/<run_id>.json`, saved after every step: `params_sampled`, `models_loaded`, `gifba_complete`, `dfba_started`, `dfba_in_progress_<calls>` (every 500 dFBA pFBA calls), then `dfba_complete`, or `failed` with the traceback. A fresh run's ID is `<array job>_<task>`. The Python scripts take:

- `--stage all|gifba|dfba`: `all` (default) runs giFBA then dFBA. `gifba` or `dfba` re-runs one stage of logged runs and keeps the other stage's results.
- `--run-id ID` resumes one run. `--run-list FILE` resumes the run on line N of FILE in array task N (blank lines and `#` comments skipped). Without either, a fresh run samples new parameters.
- `--output-dir` (default: the script's `Benchmark_*_OCfix_12152026` folder) and `--source-dir` (where resumed logs are read from; default: `--output-dir`).

A rerun keeps the run's sampled parameters, model files (in load order) and medium, and copies the log it overwrites to `<output-dir>/replaced/` first. A dFBA rerun restarts the integration from t = 0; `solve_ivp` state is not checkpointed. Logs written before checkpoint support cannot be resumed: they lack `base_env_fluxes`, and AH_BI logs list the two model files in the reverse of their load order (model 0 is *E. hallii*).

### Step-by-step

The commands below assume the cluster working folder is `~/giFBA/dFBA_runs` (where `EURO_MEDIA_FILE` points) and the `M3` conda env. Replace `<netid>` and `<vacc-login-host>` with your login.

**1. Push the code (local machine).** The cluster installs gifba from GitHub, so `origin/main` must hold the OC fix and the current `find_min_medium`:

```bash
cd ~/UVM/M3_Lab/giFBA
git push origin main
```

**2. Update gifba on the VACC.** The cluster copy predates the OC fix (the old N_orgs script still passed `v=True`), and the scripts refuse to run on it:

```bash
ssh <netid>@<vacc-login-host>
conda activate M3
python3.10 -m pip uninstall -y gifba
python3.10 -m pip install "git+https://github.com/m-3-lab/giFBA.git@main#subdirectory=package"
python3.10 -c "import gifba, benchmark_checkpoint as bc; bc.check_gifba_has_oc_fix(gifba.gifbaObject); print('gifba OK')"
```

Run that check from the folder holding `benchmark_checkpoint.py` (after step 3). It needs the OC fix, the removal of the optim cap method (every run uses the Newton cap with lazy minimum-viable-uptake LPs, so `gifba_pfba_calls` is comparable across runs) and the minimum-viable-uptake floor fix; the scripts run the same check and refuse to start without them. A GitHub install records its commit, which every run logs in `stage_history` (`gifba_commit`).

**3. Copy the scripts (local machine).**

```bash
cd ~/UVM/M3_Lab/giFBA/Examples/2_real_models/4_dfba_benchmark/vacc_scripts
scp VACC_Benchmark_AH_BI.py VACC_Benchmark_dfba_N_orgs.py benchmark_checkpoint.py VACC_Benchmark.sbatch \
    <netid>@<vacc-login-host>:~/giFBA/dFBA_runs/
```

**4. Check the run folder (VACC).**

```bash
cd ~/giFBA/dFBA_runs
mkdir -p logs/trash                                   # SLURM .out/.err go here
ls /gpfs2/scratch/rdsiegel/agora2_shared | head -3    # AGORA2 models (agora_dir_base)
ls ~/giFBA/dFBA_runs/euro_diet.tsv                    # N_orgs medium (EURO_MEDIA_FILE)
```

**5. Submit one test task per experiment, and check it before the full runs.**

```bash
sbatch --export=ALL,EXPERIMENT=AH_BI --array=1 VACC_Benchmark.sbatch
sbatch --export=ALL,EXPERIMENT=N_orgs --array=1 VACC_Benchmark.sbatch
squeue -u $USER                                       # wait until both finish
python3.10 benchmark_checkpoint.py Benchmark_AH_BI_OCfix_12152026     # expect dfba_complete: 1
python3.10 benchmark_checkpoint.py Benchmark_N_orgs_OCfix_12152026
```

A `failed` run stores its traceback in the JSON (`error`, `traceback`); the SLURM log is in `logs/trash/dfba_<job>_1.out`. With GLPK the new `find_min_medium` can fail on some genome-scale models, which shows up as a `failed` N_orgs run. Delete the test logs before the full submission, so they are not mixed into the results: `rm Benchmark_*_OCfix_12152026/*.json`.

**6. Submit the full runs** (500 tasks each, from the `#SBATCH --array` default):

```bash
sbatch --export=ALL,EXPERIMENT=AH_BI VACC_Benchmark.sbatch
sbatch --export=ALL,EXPERIMENT=N_orgs VACC_Benchmark.sbatch
```

**7. Monitor.** `squeue -u $USER` shows queued and running tasks. Count runs per status at any time:

```bash
python3.10 benchmark_checkpoint.py Benchmark_N_orgs_OCfix_12152026
```

`dfba_in_progress_*` after the jobs have ended means dFBA hit the 24 h limit; the analysis counts those runs as timed out, so they need no rerun.

**8. Re-run selected runs.** List runs by status into a run list, then re-run only the stage that needs it. Size the array to the list:

```bash
# runs that failed: re-run everything for them (same parameters and models)
python3.10 benchmark_checkpoint.py Benchmark_N_orgs_OCfix_12152026 --status failed > reruns.txt
sbatch --export=ALL,EXPERIMENT=N_orgs,STAGE=all,RUN_LIST=reruns.txt \
    --array=1-$(grep -cv '^\s*\(#\|$\)' reruns.txt) VACC_Benchmark.sbatch

# after a giFBA-only rerun moved the base medium: re-run only dFBA for those runs
python3.10 benchmark_checkpoint.py Benchmark_N_orgs_OCfix_12152026 --status dfba_stale > reruns.txt
sbatch --export=ALL,EXPERIMENT=N_orgs,STAGE=dfba,RUN_LIST=reruns.txt \
    --array=1-$(grep -cv '^\s*\(#\|$\)' reruns.txt) VACC_Benchmark.sbatch
```

`STAGE=gifba` re-runs only giFBA (for example after another gifba change). It keeps the stored dFBA result if the base medium is unchanged, and otherwise marks the run `dfba_stale` for a dFBA rerun. A single run can also be resumed by hand: `python3.10 VACC_Benchmark_AH_BI.py --stage dfba --run-id <run_id>`.

**9. Copy the results back and process them.**

```bash
# VACC
cd ~/giFBA/dFBA_runs
zip -rq Benchmark_AH_BI_OCfix_12152026.zip Benchmark_AH_BI_OCfix_12152026 -x '*/replaced/*'
zip -rq Benchmark_N_orgs_OCfix_12152026.zip Benchmark_N_orgs_OCfix_12152026 -x '*/replaced/*'

# local machine
cd ~/UVM/M3_Lab/giFBA/Examples/2_real_models/4_dfba_benchmark
scp <netid>@<vacc-login-host>:~/giFBA/dFBA_runs/Benchmark_*_OCfix_12152026.zip data/raw/
unzip -q data/raw/Benchmark_AH_BI_OCfix_12152026.zip -d data/raw/
unzip -q data/raw/Benchmark_N_orgs_OCfix_12152026.zip -d data/raw/
conda run -n M3 python process_results.py --config AH_BI_OCfix_12152026 N_orgs_OCfix_12152026
```

**10. Retire the old results** once the new ones check out: replace `data/raw/Benchmark_AH_BI.zip` and `Benchmark_N_orgs.zip` with the new archives (renamed without the suffix), set `output_dir` in both scripts back to `Benchmark_AH_BI` / `Benchmark_N_orgs`, and remove the two `*_OCfix_12152026` entries from `PRESETS` in `benchmark_analysis_utils.py`.

## Benchmark Analysis
`process_results.py` loads the raw JSON once and writes the processed tables to `data/{AH_BI,N_orgs}/` (`hyperparams_*.csv`, `model_names_*.csv`, `fluxes_*.pkl`). Run it from the benchmark directory:

```bash
cd Examples/2_real_models/4_dfba_benchmark
python process_results.py                  # every experiment
python process_results.py --config AH_BI   # one experiment
```

The notebooks read those tables and save figures to `Examples/figures/real_model_figs/dfba_benchmark/`:

- [`4_1_pca_comparison_AH_BI.ipynb`](https://github.com/m-3-lab/giFBA/blob/main/Examples/2_real_models/4_dfba_benchmark/4_1_pca_comparison_AH_BI.ipynb): PCA of giFBA and dFBA fluxes for the A. hallii / B. infantis community (needs a local AGORA2 install set in `agora_dir_base`, plus the `.mat` models in `../data/`)
- [`4_2_compare_hyperparameters.ipynb`](https://github.com/m-3-lab/giFBA/blob/main/Examples/2_real_models/4_dfba_benchmark/4_2_compare_hyperparameters.ipynb): wall clock and pFBA-call efficiency, and MAE/RPE against the dFBA hyperparameters
- [`4_3_compare_AH_BI_fluxes.ipynb`](https://github.com/m-3-lab/giFBA/blob/main/Examples/2_real_models/4_dfba_benchmark/4_3_compare_AH_BI_fluxes.ipynb): reaction-level giFBA vs. dFBA flux comparison for AH_BI, with pFBA call count against MAE and the best/worst runs' fluxes by organism (interactive plotly figure, saved as HTML)
- [`4_4_compare_N_orgs_fluxes.ipynb`](https://github.com/m-3-lab/giFBA/blob/main/Examples/2_real_models/4_dfba_benchmark/4_4_compare_N_orgs_fluxes.ipynb): reaction-level giFBA vs. dFBA flux comparison for N_orgs

Set `ACTIVE_CONFIG_NAME` at the top of `4_1` to switch between experiments; the flux notebooks are one per experiment.

The aim of this subdirectory is to be able to use this data to inform how dfba and gifba compare answering a form of the question: "giFBA is a steady state method for estimating a dfba solution, but what kind of dfba simulation is it efficiently solving?"

