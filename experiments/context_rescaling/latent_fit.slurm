#!/bin/bash
#SBATCH --job-name=ctx-latent
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --constraint=genoa
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/gpfs/AFALKNER/jmig/glmhmm/logs/ctx_latent_%A_%a.out
#SBATCH --error=/scratch/gpfs/AFALKNER/jmig/glmhmm/logs/ctx_latent_%A_%a.err
#
# context_rescaling latent-state protocol (DECISIONS §1.21a): one fit per
# array task. TASKS is a file with one line of run_latent_fit.py arguments
# per task; task i runs line i + 1.
#
#   sbatch --array=0-N --export=ALL,TASKS=work/context_rescaling/latent_tasks/<set>.txt \
#       experiments/context_rescaling/latent_fit.slurm

set -eo pipefail          # no -u: conda's activate reads $PS1 unguarded
PS1=${PS1:-}

PROJ=/scratch/gpfs/AFALKNER/jmig/glmhmm

module purge
module load anaconda3/2026.7
eval "$(conda shell.bash hook)"
conda activate glmhmm

export PYTHONPATH="$PROJ"
T="${SLURM_CPUS_PER_TASK:-16}"
export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T
export PYTHONUNBUFFERED=1

cd "$PROJ"
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${TASKS:?set TASKS to a task file}")
echo "task ${SLURM_ARRAY_TASK_ID}: ${LINE}"
# shellcheck disable=SC2086
python experiments/context_rescaling/run_latent_fit.py \
    --config experiments/context_rescaling/config.json ${LINE}
