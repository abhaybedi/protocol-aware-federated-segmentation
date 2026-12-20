#!/bin/bash -l
#SBATCH --job-name=boundary-diameter
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --time=12:00:00
#SBATCH --export=NONE
#SBATCH --output=diameter-%j.log

set -e
unset SLURM_EXPORT_ENV
cd "$SLURM_SUBMIT_DIR"
module load python/pytorch2.6py3.12
export MPLBACKEND=Agg
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-${SLURM_JOB_ID}"
python -u boundary_model/train.py --mode diameter-only "$@"
