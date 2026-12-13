"""
Phase 2A — Full Model Training
================================
Runs ZscoreSustain on all subjects for all subtype counts (1 to N_S_max).

Usage:
  python phase2a_main_model.py --dataset ADNI_3T_abeta980_delta180
  (submit via phase2a_main_model.sh)
"""

import os
import sys
import argparse
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pySuStaIn

BASE_DIR = '/home/woody/iwi5/iwi5428h/ADNI_1785/sustain_runs'

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', required=True)
args = parser.parse_args()

DATASET_NAME = args.dataset
PIPELINE_DIR = os.path.join(BASE_DIR, DATASET_NAME, 'pipeline_data')
FIGURES_DIR  = os.path.join(PIPELINE_DIR, 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)

print('=' * 60)
print('PHASE 2A — Full Model Training')
print(f'  Dataset: {DATASET_NAME}')
print('=' * 60)

# Load Phase 1 outputs
print('\n[1/3] Loading Phase 1 outputs...')
sustain_data = np.load(os.path.join(PIPELINE_DIR, 'sustain_data.npy'))

with open(os.path.join(PIPELINE_DIR, 'biomarkers.pkl'), 'rb') as f:
    biomarkers = pickle.load(f)
with open(os.path.join(PIPELINE_DIR, 'sustain_config.pkl'), 'rb') as f:
    cfg = pickle.load(f)

N_startpoints     = cfg['N_startpoints']
N_S_max           = cfg['N_S_max']
N_iterations_MCMC = cfg['N_iterations_MCMC']
Z_vals            = cfg['Z_vals']
Z_max             = cfg['Z_max']
dataset_name      = cfg['dataset_name']
output_folder     = cfg['output_folder']

os.makedirs(output_folder, exist_ok=True)

print(f'  sustain_data shape:  {sustain_data.shape}')
print(f'  N_startpoints:       {N_startpoints}')
print(f'  N_S_max:             {N_S_max}')
print(f'  N_iterations_MCMC:   {N_iterations_MCMC}')
print(f'  output_folder:       {output_folder}')

# Run SuStaIn
print('\n[2/3] Running full model...')
sustain_input = pySuStaIn.ZscoreSustain(
    sustain_data, Z_vals, Z_max, biomarkers,
    N_startpoints, N_S_max, N_iterations_MCMC,
    output_folder, dataset_name, False
)

sustain_input.run_sustain_algorithm()

# MCMC diagnostic figures
print('\n[3/3] Saving MCMC diagnostic figures...')
fig_trace, ax_trace = plt.subplots(figsize=(14, 5))
fig_hist,  ax_hist  = plt.subplots(figsize=(10, 5))

for s in range(N_S_max):
    pkl_path = os.path.join(output_folder, 'pickle_files',
                            f'{dataset_name}_subtype{s}.pickle')
    with open(pkl_path, 'rb') as f:
        pk = pickle.load(f)
    ll = pk['samples_likelihood']
    ax_trace.plot(range(N_iterations_MCMC), ll, label=f'{s+1} subtype(s)', alpha=0.7)
    ax_hist.hist(ll, alpha=0.5, bins=40, label=f'{s+1} subtype(s)')

ax_trace.set_xlabel('MCMC iteration')
ax_trace.set_ylabel('Log likelihood')
ax_trace.set_title(f'MCMC trace — {DATASET_NAME}')
ax_trace.legend()
fig_trace.tight_layout()
fig_trace.savefig(os.path.join(FIGURES_DIR, '05_mcmc_trace.png'), dpi=150, bbox_inches='tight')
plt.close(fig_trace)

ax_hist.set_xlabel('Log likelihood')
ax_hist.set_ylabel('Count')
ax_hist.set_title(f'Likelihood histograms — {DATASET_NAME}')
ax_hist.legend()
fig_hist.tight_layout()
fig_hist.savefig(os.path.join(FIGURES_DIR, '06_likelihood_histograms.png'), dpi=150, bbox_inches='tight')
plt.close(fig_hist)

print()
print('=' * 60)
print('PHASE 2A COMPLETE')
print(f'Pickles: {output_folder}/pickle_files/')
print(f'Next:    sbatch phase2b_cv_folds.sh --dataset {DATASET_NAME}')
print('=' * 60)
