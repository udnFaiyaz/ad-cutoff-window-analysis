#!/bin/bash
#SBATCH --job-name=sustain_cv
#SBATCH --array=0-9
#SBATCH --time=24:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=8
#SBATCH --output=/home/woody/iwi5/iwi5428h/ADNI_1785/logs/sustain_cv_%A_%a.out
#SBATCH --error=/home/woody/iwi5/iwi5428h/ADNI_1785/logs/sustain_cv_%A_%a.err

# Usage: sbatch phase2b_cv_folds.sh ADNI_3T_abeta980_delta180
DATASET=$1
FOLD=$SLURM_ARRAY_TASK_ID

echo "================================================"
echo "Phase 2B — CV Fold $FOLD"
echo "Dataset:   $DATASET"
echo "Array Job: $SLURM_ARRAY_JOB_ID"
echo "Task ID:   $FOLD"
echo "Node:      $SLURMD_NODENAME"
echo "Start:     $(date)"
echo "================================================"

mkdir -p /home/woody/iwi5/iwi5428h/ADNI_1785/logs
source /home/woody/iwi5/iwi5428h/envs/sustain_env/bin/activate

python3 /home/woody/iwi5/iwi5428h/ADNI_1785/scripts/zscoresustain_pipeline/phase2b_cv_folds.py \
    --dataset $DATASET --fold $FOLD

echo "================================================"
echo "Fold $FOLD complete"
echo "End: $(date)"
echo "================================================"
