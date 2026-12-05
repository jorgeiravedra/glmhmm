#!/bin/bash
#SBATCH --job-name=ctx-latent-job
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --constraint=genoa
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/gpfs/AFALKNER/jmig/glmhmm/logs/ctx_latent_job_%j.out
#SBATCH --error=/scratch/gpfs/AFALKNER/jmig/glmhmm/logs/ctx_latent_job_%j.err
#
# One-off context_rescaling latent-state script (DECISIONS §1.34), e.g.
#   sbatch --export=ALL,SCRIPT=run_latent_truth.py experiments/context_rescaling/latent_job.slurm
#   sbatch --export=ALL,SCRIPT=run_cov_check.py,ARGS="--seeds 0" experiments/context_rescaling/latent_job.slurm

set -eo pipefail          # no -u: conda's activate reads $PS1 unguarded
PS1=${PS1:-}

PROJ=/scratch/gpfs/AFALKNER/jmig/glmhmm

module purge
module load anaconda3/2026.7
eval "$(conda shell.bash hook)"
conda activate glmhmm

export PYTHONPATH="$PROJ"
T="${SLURM_CPUS_PER_TASK:-8}"
export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T
export PYTHONUNBUFFERED=1

cd "$PROJ"
# shellcheck disable=SC2086
python "experiments/context_rescaling/${SCRIPT:?set SCRIPT}" \
    --config experiments/context_rescaling/config.json ${ARGS:-}
