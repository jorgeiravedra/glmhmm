#!/bin/bash
#SBATCH --job-name=glmhmm-analyses
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-0%20
#SBATCH --output=/scratch/gpfs/AFALKNER/jmig/glmhmm/logs/an_%A_%a.out
#SBATCH --error=/scratch/gpfs/AFALKNER/jmig/glmhmm/logs/an_%A_%a.err
#SBATCH --mail-type=fail
#SBATCH --mail-user=CHANGEME@princeton.edu
#
# Stage 4: the K=1 analyses. Build the manifest first, which prints the range:
#   python hpc/analyses.py --config hpc/config.json --build-manifest
#   sbatch --array=0-<N-1>%20 hpc/analyses_array.slurm
#   python hpc/analyses.py --config hpc/config.json --collect
#
# Tasks are heterogeneous in cost. 'partition' refits the LOAO set once per
# knocked-out feature group (~7x a plain sweep) and 'shuffle' once per shuffle
# (~n_shuffle x); 'ceiling' and 'peranimal' are cheap. Walltime is sized for
# the slowest, so most tasks will finish far inside it -- that is fine, and
# cheaper than two array jobs.
#
# --mem must hold one design matrix plus working space: ar0 is roughly
# 4.3M frames x 124 predictors x 8 bytes = 4.3 GB, and 'pooling' makes subset
# copies. %20 caps concurrency, so the real footprint is 20 x --mem.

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
python hpc/analyses.py --config hpc/config.json --task-id "$SLURM_ARRAY_TASK_ID"
