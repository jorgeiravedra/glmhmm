#!/bin/bash
#SBATCH --job-name=glmhmm-knots
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --array=0-0%12
#SBATCH --output=/scratch/gpfs/AFALKNER/jmig/glmhmm/logs/knot_%A_%a.out
#SBATCH --error=/scratch/gpfs/AFALKNER/jmig/glmhmm/logs/knot_%A_%a.err
#SBATCH --mail-type=fail
#SBATCH --mail-user=CHANGEME@princeton.edu
#
# Drift knot-spacing sweep. Build the manifest first; it prints the range:
#   python hpc/knot_sweep.py --config hpc/config.json --build-manifest
#   sbatch --array=0-<N-1>%12 hpc/knot_sweep.slurm
#   python hpc/knot_sweep.py --config hpc/config.json --collect
#
# Each task builds its own SessionSet from the raw pickles, so it is heavier
# than a fit task: budget for the design matrix plus the LOAO sweep plus the
# variance partition (which refits once per feature group).
#
# Tasks are independent and skip existing outputs, so a partial array can be
# topped up by resubmitting the same range.

set -eo pipefail          # no -u: conda's activate reads $PS1 unguarded
PS1=${PS1:-}

PROJ=/scratch/gpfs/AFALKNER/jmig/glmhmm

module purge
module load anaconda3/2026.7
eval "$(conda shell.bash hook)"
conda activate glmhmm

export PYTHONPATH="$PROJ"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

cd "$PROJ"
python hpc/knot_sweep.py --config hpc/config.json --task-id "$SLURM_ARRAY_TASK_ID"
