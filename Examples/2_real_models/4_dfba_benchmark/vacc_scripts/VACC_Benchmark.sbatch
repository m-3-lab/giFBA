#!/bin/bash
# giFBA vs. clamped dFBA benchmark on the UVM VACC: one array task = one benchmark run.
# Resources match dfba_N_orgs.sh, the script the original N_orgs runs were submitted with.
# Submit from vacc_scripts/; SLURM logs go to logs/trash/, which must exist.
#
# Flags (pass with --export=ALL,...):
#   EXPERIMENT  AH_BI (A. hallii / B. infantis pair) or N_orgs (1-10 member Monte Carlo). Required.
#   STAGE       all (default), gifba or dfba. gifba/dfba re-run one stage of logged runs
#               and need RUN_LIST.
#   RUN_LIST    File of run IDs, one per line; array task N resumes line N.
#   EXTRA_ARGS  Anything else for the Python script, e.g. "--output-dir Benchmark_test".
#
# Fresh runs (task N writes <output-dir>/<array job>_<N>.json):
#   sbatch --export=ALL,EXPERIMENT=N_orgs VACC_Benchmark.sbatch
#   sbatch --export=ALL,EXPERIMENT=AH_BI VACC_Benchmark.sbatch
#
# Re-run only dFBA for failed or stale runs (size the array to the list):
#   python3.10 benchmark_checkpoint.py Benchmark_N_orgs_OCfix_12152026 --status failed dfba_stale > reruns.txt
#   sbatch --export=ALL,EXPERIMENT=N_orgs,STAGE=dfba,RUN_LIST=reruns.txt \
#       --array=1-$(grep -cv '^\s*\(#\|$\)' reruns.txt) VACC_Benchmark.sbatch
#SBATCH --partition=general
#SBATCH --mail-user=rdsiegel@uvm.edu
#SBATCH --mail-type=END,FAIL
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --mem=40G
#SBATCH --account=pi-dbernste
#SBATCH --job-name=dfba
#SBATCH --array=1-500
#SBATCH --output=logs/trash/%x_%A_%a.out
#SBATCH --error=logs/trash/%x_%A_%a.err
#SBATCH --time=24:00:00

source ~/.bashrc
set -x

conda activate M3

# pick the benchmark script for the experiment
case "${EXPERIMENT:-}" in
    AH_BI)  SCRIPT=VACC_Benchmark_AH_BI.py ;;
    N_orgs) SCRIPT=VACC_Benchmark_dfba_N_orgs.py ;;
    *) echo "set EXPERIMENT=AH_BI or EXPERIMENT=N_orgs (got '${EXPERIMENT:-}')" >&2; exit 1 ;;
esac

# build the stage and run-selection options
ARGS=(--stage "${STAGE:-all}")
if [[ -n "${RUN_LIST:-}" ]]; then
    ARGS+=(--run-list "${RUN_LIST}")
fi

python3.10 "${SCRIPT}" "${ARGS[@]}" ${EXTRA_ARGS:-}
