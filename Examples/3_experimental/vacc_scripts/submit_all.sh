#!/bin/bash
# Submit all four runs (giFBA and MICOM, species and genus) as SLURM arrays.
# Run from this folder:  bash submit_all.sh [N_TASKS]
# Re-running resubmits everything; finished cultures are skipped, so this also resumes
# tasks that hit the time limit.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

N_TASKS="${1:-100}"
for method in gifba micom; do
    for rank in species genus; do
        sbatch --job-name="invitro_${method}_${rank}" \
            --array="1-${N_TASKS}" \
            --export=ALL,METHOD="${method}",RANK="${rank}" \
            VACC_simulate.sbatch
    done
done
