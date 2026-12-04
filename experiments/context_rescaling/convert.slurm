#!/bin/bash
#SBATCH --job-name=ctx-convert
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/gpfs/AFALKNER/jmig/glmhmm/logs/ctx_convert_%j.out
#SBATCH --error=/scratch/gpfs/AFALKNER/jmig/glmhmm/logs/ctx_convert_%j.err
#
# context_rescaling: traces + index + cluster file -> aligned per-session
# pickles in work/context_rescaling/converted/ (see run_convert.py).
#
#   sbatch experiments/context_rescaling/convert.slurm
#
# I/O bound and single-threaded. Peak memory: two feature columns (~0.35 GB)
# + the converted output (~2 GB) + h5py buffers; 24G leaves room. The first
# run also hashes the three inputs (~20 GB) into work/hashes/.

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
python experiments/context_rescaling/run_convert.py --config experiments/context_rescaling/config.json
