#!/bin/bash
#SBATCH --job-name=dataset_qc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=24:00:00
set -eu
# Slurm starts in the folder where you submitted the job.
test -x .venv/bin/python || { echo 'Set up .venv before submitting.'; exit 1; }
export MPLBACKEND=Agg
exec .venv/bin/python -u dataset_qc/run.py
