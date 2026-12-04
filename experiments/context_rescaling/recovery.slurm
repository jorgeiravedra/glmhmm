#!/bin/bash
#SBATCH --job-name=ctx-recovery
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/gpfs/AFALKNER/jmig/glmhmm/logs/ctx_recovery_%j.out
#SBATCH --error=/scratch/gpfs/AFALKNER/jmig/glmhmm/logs/ctx_recovery_%j.err
#
# context_rescaling: recovery of the Q1-Q4 metrics on planted changes
# (run_recovery.py). Real designs + pre-fit filters + phase-randomised
# pre residuals; no post neural data is read.
#
#   sbatch experiments/context_rescaling/recovery.slurm
#   sbatch --export=ALL,REC_ARGS="--animals R157 --seeds 1" experiments/context_rescaling/recovery.slurm

set -eo pipefail          # no -u: conda's activate reads $PS1 unguarded
PS1=${PS1:-}

PROJ=/scratch/gpfs/AFALKNER/jmig/glmhmm

module purge
module load anaconda3/2026.7
eval "$(conda shell.bash hook)"
conda activate glmhmm

export PYTHONPATH="$PROJ"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

cd "$PROJ"
python experiments/context_rescaling/run_recovery.py --config experiments/context_rescaling/config.json ${REC_ARGS:-}
