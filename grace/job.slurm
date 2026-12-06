#!/bin/bash
##ENVIRONMENT SETTINGS; CHANGE WITH CAUTION
#SBATCH --export=NONE
#SBATCH --get-user-env
#
##NECESSARY JOB SPECIFICATIONS
#SBATCH --job-name=rde
#SBATCH --time=1:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --output=logs/%x_%A_%a.out
#
# Usage (from $SCRATCH/rde_project):
#   sbatch --job-name=rde_tune --array=0-8  --export=STAGE=tune grace/job.slurm
#   sbatch --job-name=rde_main --array=0-20 --export=STAGE=main --dependency=afterany:<tune_id> grace/job.slurm
source "$SCRATCH/rde_project/grace/env.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1      # everything was downloaded by setup.sh
nvidia-smi -L
echo "stage=$STAGE index=$SLURM_ARRAY_TASK_ID host=$(hostname)"
$PY run_experiments.py --stage "$STAGE" --index "$SLURM_ARRAY_TASK_ID" --tune_steps 400
