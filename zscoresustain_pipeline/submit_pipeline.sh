#!/bin/bash
# Submit full pipeline for one dataset
# Usage: bash submit_pipeline.sh ADNI_3T_abeta980_delta180

DATASET=$1
SCRIPTS_DIR="/home/woody/iwi5/iwi5428h/ADNI_1785/scripts/zscoresustain_pipeline/"
LOGS_DIR="/home/woody/iwi5/iwi5428h/ADNI_1785/logs"
BASE_DIR="/home/woody/iwi5/iwi5428h/ADNI_1785/sustain_runs"

mkdir -p $LOGS_DIR

echo "================================================"
echo "SuStaIn Pipeline Submission"
echo "Dataset: $DATASET"
echo "$(date)"
echo "================================================"

# Check Phase 1 outputs
PIPELINE_DIR="$BASE_DIR/$DATASET/pipeline_data"
required=(
    "$PIPELINE_DIR/sustain_data.npy"
    "$PIPELINE_DIR/biomarkers.pkl"
    "$PIPELINE_DIR/sustain_config.pkl"
    "$PIPELINE_DIR/cv_fold_indices.pkl"
    "$PIPELINE_DIR/zscored_data.csv"
)

echo ""
echo "Checking Phase 1 outputs..."
all_exist=true
for f in "${required[@]}"; do
    if [ ! -f "$f" ]; then
        echo "  MISSING: $f"
        all_exist=false
    else
        echo "  OK: $f"
    fi
done

if [ "$all_exist" = false ]; then
    echo ""
    echo "ERROR: Run Phase 1 first:"
    echo "  python3 $SCRIPTS_DIR/phase1_prepare_data.py \\"
    echo "      --input <sustain_input.csv> --dataset $DATASET"
    exit 1
fi

echo ""
echo "Submitting Phase 2A and 2B..."

JOB_A=$(sbatch --parsable $SCRIPTS_DIR/phase2a_main_model.sh $DATASET)
echo "  Phase 2A submitted: Job $JOB_A"

JOB_B=$(sbatch --parsable $SCRIPTS_DIR/phase2b_cv_folds.sh $DATASET)
echo "  Phase 2B submitted: Job $JOB_B (array)"

echo ""
echo "Monitor: squeue -u $USER"
echo ""
echo "When both complete, run Phase 3:"
echo "  python3 $SCRIPTS_DIR/phase3_collect_results.py --dataset $DATASET"
echo "================================================"
