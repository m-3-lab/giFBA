#!/bin/bash
# One array task = every N-th culture for one method and rank. Submit with submit_all.sh,
# which sets METHOD and RANK, or by hand:
#   sbatch --export=ALL,METHOD=gifba,RANK=species --array=1-100 VACC_simulate.sbatch
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --account=pi-dbernste
#SBATCH --job-name=invitro_sim
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --time=24:00:00

source ~/.bashrc
set -euo pipefail
conda activate M3

: "${METHOD:?set METHOD=gifba or micom}"
: "${RANK:?set RANK=species or genus}"
WORK_DIR="${WORK_DIR:-/gpfs2/scratch/${USER}/gifba_invitro_work}"

python VACC_simulate.py \
    --method "${METHOD}" \
    --rank "${RANK}" \
    --work-dir "${WORK_DIR}" \
    ${EXTRA_ARGS:-}
