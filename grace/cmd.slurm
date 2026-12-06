#!/bin/bash
##ENVIRONMENT SETTINGS; CHANGE WITH CAUTION
#SBATCH --export=NONE
#SBATCH --get-user-env
#
##NECESSARY JOB SPECIFICATIONS
#SBATCH --job-name=rde_cmd
#SBATCH --time=2:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --output=logs/%x_%j.out
#
# Usage: sbatch --job-name=ext_qwen grace/cmd.slurm bench_external.py --system qwen
source "$SCRATCH/rde_project/grace/env.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
module load Tesseract >/dev/null 2>&1 || true
nvidia-smi -L
$PY "$@"
