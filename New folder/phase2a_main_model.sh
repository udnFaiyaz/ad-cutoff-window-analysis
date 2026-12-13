#!/bin/bash
#SBATCH --job-name=sustain_main
#SBATCH --time=24:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=8
#SBATCH --output=/home/woody/iwi5/iwi5428h/ADNI_1785/logs/sustain_main_%j.out
#SBATCH --error=/home/woody/iwi5/iwi5428h/ADNI_1785/logs/sustain_main_%j.err

# Usage: sbatch phase2a_main_model.sh ADNI_3T_abeta980_delta180
DATASET=$1

echo "================================================"
echo "Phase 2A — Full Model Training"
echo "Dataset:   $DATASET"
echo "Job ID:    $SLURM_JOB_ID"
echo "Node:      $SLURMD_NODENAME"
echo "Start:     $(date)"
echo "================================================"

mkdir -p /home/woody/iwi5/iwi5428h/ADNI_1785/logs
source /home/woody/iwi5/iwi5428h/envs/sustain_env/bin/activate

python3 /home/woody/iwi5/iwi5428h/ADNI_1785/scripts/zscoresustain_pipeline/phase2a_main_model.py \
    --dataset $DATASET

echo "================================================"
echo "Phase 2A complete"
echo "End: $(date)"
echo "================================================"
