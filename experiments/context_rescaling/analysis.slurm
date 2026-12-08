#!/bin/bash
#SBATCH --job-name=ctx-analysis
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/gpfs/AFALKNER/jmig/glmhmm/logs/ctx_analysis_%j.out
#SBATCH --error=/scratch/gpfs/AFALKNER/jmig/glmhmm/logs/ctx_analysis_%j.err
#
# context_rescaling: per-animal fits and Q1-Q4 summaries (run_analysis.py).
# Sham post data stays blinded. Unblinded runs happen only inside
# run_unblind.py (unblind_guard refuses a direct --unblind-sham; §1.93 A).
#
#   sbatch experiments/context_rescaling/analysis.slurm
#   sbatch --export=ALL,AN_ARGS="--reprepare" experiments/context_rescaling/analysis.slurm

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
python experiments/context_rescaling/run_analysis.py --config experiments/context_rescaling/config.json ${AN_ARGS:-}
