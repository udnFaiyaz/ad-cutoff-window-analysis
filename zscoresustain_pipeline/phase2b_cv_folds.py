"""
Phase 2B — Single CV Fold
===========================
Runs one CV fold. Called by SLURM array with fold index as argument.

Usage:
  python phase2b_cv_fold.py --dataset ADNI_3T_abeta980_delta180 --fold 0
  (called automatically by phase2b_cv_folds.sh)
"""

import os
import sys
import argparse
import pickle
import numpy as np
import pySuStaIn

BASE_DIR = '/home/woody/iwi5/iwi5428h/ADNI_1785/sustain_runs'

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', required=True)
parser.add_argument('--fold',    type=int, required=True)
args = parser.parse_args()

DATASET_NAME = args.dataset
fold         = args.fold
PIPELINE_DIR = os.path.join(BASE_DIR, DATASET_NAME, 'pipeline_data')

print('=' * 60)
print(f'PHASE 2B — CV Fold {fold}')
print(f'  Dataset: {DATASET_NAME}')
print('=' * 60)

sustain_data = np.load(os.path.join(PIPELINE_DIR, 'sustain_data.npy'))

with open(os.path.join(PIPELINE_DIR, 'biomarkers.pkl'), 'rb') as f:
    biomarkers = pickle.load(f)
with open(os.path.join(PIPELINE_DIR, 'sustain_config.pkl'), 'rb') as f:
    cfg = pickle.load(f)
with open(os.path.join(PIPELINE_DIR, 'cv_fold_indices.pkl'), 'rb') as f:
    test_idxs = pickle.load(f)

N_startpoints     = cfg['N_startpoints']
N_S_max           = cfg['N_S_max']
N_iterations_MCMC = cfg['N_iterations_MCMC']
Z_vals            = cfg['Z_vals']
Z_max             = cfg['Z_max']
dataset_name      = cfg['dataset_name']
output_folder     = cfg['output_folder']

os.makedirs(output_folder, exist_ok=True)

print(f'  sustain_data shape: {sustain_data.shape}')
print(f'  N_S_max:            {N_S_max}')
print(f'  N_iterations_MCMC:  {N_iterations_MCMC}')
print(f'  fold:               {fold} / {len(test_idxs) - 1}')
print(f'  test fold size:     {len(test_idxs[fold])} subjects')

print(f'\nInitialising ZscoreSustain for fold {fold}...')
sustain_input = pySuStaIn.ZscoreSustain(
    sustain_data, Z_vals, Z_max, biomarkers,
    N_startpoints, N_S_max, N_iterations_MCMC,
    output_folder, dataset_name, False
)

print(f'\nRunning CV fold {fold}...')
sustain_input.cross_validate_sustain_model(test_idxs, select_fold=fold)

print()
print('=' * 60)
print(f'FOLD {fold} COMPLETE')
print(f'Pickles: {output_folder}/pickle_files/')
print('=' * 60)
