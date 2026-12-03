#!/bin/bash
#SBATCH --job-name=glmhmm-inspect
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/gpfs/AFALKNER/jmig/glmhmm/logs/insp_%A_%a.out
#SBATCH --error=/scratch/gpfs/AFALKNER/jmig/glmhmm/logs/insp_%A_%a.err
#SBATCH --mail-type=end,fail
#SBATCH --mail-user=CHANGEME@princeton.edu
#
# Post-hoc inspection tools, on a compute node. These fit a full model
# (4.3M frames x 124 predictors is ~4.3 GB for X alone, plus EM working
# space), which is why they get killed on a login node -- that is the
# scheduler enforcing login-node limits, not a bug.
#
# rank_inspect, one rank per array task:
#     sbatch --array=0-6 hpc/inspect.slurm
#   ranks come from RANKS below; the array index selects one.
#
# a single rank:
#     sbatch --export=ALL,RANKS=4 --array=0-0 hpc/inspect.slurm
#
# a different tool (no array needed):
#     sbatch --export=ALL,TOOL=observer_check --array=0-0 hpc/inspect.slurm
#     sbatch --export=ALL,TOOL=figures --array=0-0 hpc/inspect.slurm
#     sbatch --export=ALL,TOOL=schematic --array=0-0 hpc/inspect.slurm
#
# a non-default variant:
#     sbatch --export=ALL,VARIANT=ar0_gated --array=0-6 hpc/inspect.slurm

set -eo pipefail          # no -u: conda's activate reads $PS1 unguarded
PS1=${PS1:-}

PROJ=/scratch/gpfs/AFALKNER/jmig/glmhmm
TOOL=${TOOL:-rank_inspect}
RANKS=${RANKS:-"1 2 3 4 5 6 8"}
VARIANT=${VARIANT:-}
IDX=${SLURM_ARRAY_TASK_ID:-0}

module purge
module load anaconda3/2026.7
eval "$(conda shell.bash hook)"
conda activate glmhmm

export PYTHONPATH="$PROJ"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1
# matplotlib's font cache defaults to $HOME, which has a small quota and is
# shared across concurrent array tasks; point it at scratch instead.
export MPLCONFIGDIR=/scratch/gpfs/$USER/mplcache

cd "$PROJ"
VARG=""
if [ -n "$VARIANT" ]; then VARG="--variant $VARIANT"; fi

case "$TOOL" in
  rank_inspect)
    # Each task writes rank_{loadings,profiles,kernels} into its own
    # directory, so concurrent tasks do not overwrite one another.
    RARR=($RANKS)
    R=${RARR[$IDX]}
    if [ -z "$R" ]; then
      echo "no rank at array index $IDX (ranks: $RANKS)" >&2; exit 2
    fi
    OUT="$PROJ/results/figures/rank${R}"
    mkdir -p "$OUT"
    echo "=== rank_inspect: rank $R -> $OUT"
    python hpc/rank_inspect.py --config hpc/config.json \
        --rank "$R" --out "$OUT" $VARG
    ;;
  observer_check)
    python hpc/observer_check.py --config hpc/config.json
    ;;
  figures)
    python hpc/figures.py --config hpc/config.json $VARG
    ;;
  schematic)
    python hpc/schematic.py --out "$PROJ/results/figures" \
        --from-config hpc/config.json ${VARIANT:+--variant $VARIANT}
    ;;
  *)
    echo "unknown TOOL=$TOOL (rank_inspect|observer_check|figures|schematic)" >&2
    exit 2
    ;;
esac
echo "=== done"
