#!/bin/bash
# Submit the in vitro simulations as SLURM arrays, one array per method and rank.
# Run from this folder:
#   bash submit_all.sh                  # giFBA and MICOM, species and genus
#   bash submit_all.sh gifba            # giFBA only
#   bash submit_all.sh micom            # MICOM only
#
# giFBA uses GLPK and runs N_TASKS tasks at once. MICOM uses Gurobi, so its arrays are
# capped at MICOM_MAX_RUNNING tasks at a time across both ranks to stay within the
# license's session limit. Override with environment variables, e.g.
#   N_TASKS=200 MICOM_TASKS=20 MICOM_MAX_RUNNING=2 bash submit_all.sh
#
# Re-running resubmits; finished cultures are skipped, so this also resumes tasks that
# hit the time limit.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

METHODS="${1:-gifba micom}"
N_TASKS="${N_TASKS:-100}"            # giFBA tasks per rank
MICOM_TASKS="${MICOM_TASKS:-20}"     # MICOM tasks per rank (~80 cultures each)
MICOM_MAX_RUNNING="${MICOM_MAX_RUNNING:-2}"  # Gurobi sessions available
MICOM_TIME="${MICOM_TIME:-30:00:00}" # must fit the partition limit (sinfo -p general -o "%P %l")

for method in ${METHODS}; do
    if [ "${method}" = "micom" ]; then
        # The two ranks run one after the other so at most MICOM_MAX_RUNNING sessions
        # are ever open: genus waits for every species task to finish.
        species_job=$(sbatch --parsable --job-name="invitro_micom_species" \
            --array="1-${MICOM_TASKS}%${MICOM_MAX_RUNNING}" \
            --export=ALL,METHOD=micom,RANK=species,EXTRA_ARGS="--micom-solver gurobi" \
            --time="${MICOM_TIME}" \
            VACC_simulate.sbatch)
        echo "micom species: job ${species_job}"
        genus_job=$(sbatch --parsable --job-name="invitro_micom_genus" \
            --array="1-${MICOM_TASKS}%${MICOM_MAX_RUNNING}" \
            --dependency="afterany:${species_job}" \
            --export=ALL,METHOD=micom,RANK=genus,EXTRA_ARGS="--micom-solver gurobi" \
            --time="${MICOM_TIME}" \
            VACC_simulate.sbatch)
        echo "micom genus: job ${genus_job} (starts after ${species_job})"
    else
        for rank in species genus; do
            job=$(sbatch --parsable --job-name="invitro_${method}_${rank}" \
                --array="1-${N_TASKS}" \
                --export=ALL,METHOD="${method}",RANK="${rank}" \
                VACC_simulate.sbatch)
            echo "${method} ${rank}: job ${job}"
        done
    fi
done
