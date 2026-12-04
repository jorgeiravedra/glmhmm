#!/bin/bash
#SBATCH --job-name=ctx-entry
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/gpfs/AFALKNER/jmig/glmhmm/logs/ctx_entry_%j.out
#SBATCH --error=/scratch/gpfs/AFALKNER/jmig/glmhmm/logs/ctx_entry_%j.err
#
# context_rescaling: entry-triggered observed vs model decomposition (run_entry.py).
# Sham post data stays blinded unless AN_ARGS=--unblind-sham (run once, for
# the confirmatory tests; DECISIONS.md §1.2).
#
#   sbatch experiments/context_rescaling/entry.slurm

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
python experiments/context_rescaling/run_entry.py --config experiments/context_rescaling/config.json ${AN_ARGS:-}
