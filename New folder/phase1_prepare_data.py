"""
Phase 1 — Data Preparation, Z-scoring and CV Fold Setup
========================================================
Reads a single SuStaIn input CSV (one of the 12 threshold combinations),
fits OLS regression on CN subjects (Diagnosis==0) correcting for
Age, Sex, Headsize, APOE4, YearsEducation, computes z-scores,
generates CV fold indices, and saves all outputs for Phase 2.

Usage:
  python phase1_prepare_data.py --input sustain_3T_abeta980_delta180.csv \
                                --dataset ADNI_3T_abeta980_delta180

All outputs go to: BASE_DIR/<dataset_name>/pipeline_data/
"""

import os
import argparse
import numpy as np
import pandas as pd
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf
import sklearn.model_selection

# ══════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════
BASE_DIR   = '/home/woody/iwi5/iwi5428h/ADNI_1785/sustain_runs'

# SuStaIn settings — from Supplementary Table 5
N_startpoints     = 25
N_S_max           = 5
N_iterations_MCMC = int(1e6)
N_folds           = 10
RANDOM_SEED       = 14

COVARIATES = ['Age', 'Sex', 'Headsize', 'APOE4', 'YearsEducation']

BIOMARKERS = [
    'Frontal_lobe', 'Temporal_lobe', 'Parietal_lobe', 'Occipital_lobe',
    'Cingulate_lobe', 'Insula_lobe',
    'Accumbens', 'Amygdala', 'Caudate', 'Hippocampus',
    'Pallidum', 'Putamen', 'Thalamus',
]

# Per-biomarker Z_vals and Z_max — Supplementary Table 6 (ADNI 3T)
BIOMARKER_SETTINGS_3T = {
    'Frontal_lobe':  (2, 3), 'Temporal_lobe': (3, 5),
    'Parietal_lobe': (3, 5), 'Occipital_lobe':(2, 3),
    'Cingulate_lobe':(3, 5), 'Insula_lobe':   (2, 3),
    'Accumbens':     (3, 5), 'Amygdala':      (3, 5),
    'Caudate':       (1, 2), 'Hippocampus':   (3, 5),
    'Pallidum':      (2, 3), 'Putamen':       (2, 3),
    'Thalamus':      (2, 3),
}

# Per-biomarker Z_vals and Z_max — Supplementary Table 6 (ADNI 1.5T)
BIOMARKER_SETTINGS_15T = {
    'Frontal_lobe':  (3, 5), 'Temporal_lobe': (3, 5),
    'Parietal_lobe': (3, 5), 'Occipital_lobe':(2, 3),
    'Cingulate_lobe':(2, 3), 'Insula_lobe':   (2, 3),
    'Accumbens':     (2, 3), 'Amygdala':      (3, 5),
    'Caudate':       (1, 2), 'Hippocampus':   (3, 5),
    'Pallidum':      (2, 3), 'Putamen':       (2, 3),
    'Thalamus':      (2, 3),
}

def build_zvecs(settings, biomarkers):
    max_R  = max(settings[b][0] for b in biomarkers)
    Z_vals = np.zeros((len(biomarkers), max_R))
    for i, b in enumerate(biomarkers):
        R = settings[b][0]
        Z_vals[i, :R] = np.arange(1, R + 1)
    Z_max = np.array([settings[b][1] for b in biomarkers], dtype=float)
    return Z_vals, Z_max

# ══════════════════════════════════════════════════════
# PARSE ARGS
# ══════════════════════════════════════════════════════
parser = argparse.ArgumentParser()
parser.add_argument('--input',   required=True, help='Path to SuStaIn input CSV')
parser.add_argument('--dataset', required=True, help='Dataset name e.g. ADNI_3T_abeta980_delta180')
args = parser.parse_args()

INPUT_CSV    = args.input
DATASET_NAME = args.dataset

# Infer scanner from dataset name
IS_15T = '1_5T' in DATASET_NAME or '1.5T' in DATASET_NAME
BIOMARKER_SETTINGS = BIOMARKER_SETTINGS_15T if IS_15T else BIOMARKER_SETTINGS_3T

OUTPUT_DIR  = os.path.join(BASE_DIR, DATASET_NAME, 'pipeline_data')
FIGURES_DIR = os.path.join(OUTPUT_DIR, 'figures')
SUSTAIN_OUT = os.path.join(BASE_DIR, DATASET_NAME, 'sustain_output')

os.makedirs(OUTPUT_DIR,  exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(SUSTAIN_OUT, exist_ok=True)

print('=' * 60)
print('PHASE 1 — Data Preparation and Z-scoring')
print(f'  Dataset:  {DATASET_NAME}')
print(f'  Input:    {INPUT_CSV}')
print(f'  Scanner:  {"1.5T" if IS_15T else "3T"}')
print(f'  Output:   {OUTPUT_DIR}')
print('=' * 60)

# ══════════════════════════════════════════════════════
# STEP 1 — Load data
# ══════════════════════════════════════════════════════
print('\n[1/6] Loading data...')
data = pd.read_csv(INPUT_CSV)
print(f'  Shape: {data.shape}')
print(f'  Diagnosis:\n{data["Diagnosis"].value_counts().to_string()}')

# Encode Sex: M=1, F=0
data['Sex'] = data['Sex'].map({'M': 1, 'F': 0})

cn_mask = data['Diagnosis'] == 0
print(f'  CN (0): {cn_mask.sum()}  |  Patients (1): {(~cn_mask).sum()}')

# Build Z_vals and Z_max
Z_vals, Z_max = build_zvecs(BIOMARKER_SETTINGS, BIOMARKERS)
N_events = int(sum(BIOMARKER_SETTINGS[b][0] for b in BIOMARKERS))
print(f'  N biomarkers: {len(BIOMARKERS)}')
print(f'  N events:     {N_events}')
print(f'  N stages:     {N_events + 1}')

# ══════════════════════════════════════════════════════
# STEP 2 — Raw distribution figures
# ══════════════════════════════════════════════════════
print('\n[2/6] Plotting raw distributions...')
ncols = 3
nrows = (len(BIOMARKERS) + ncols - 1) // ncols
fig, axes = plt.subplots(nrows, ncols, figsize=(15, 4 * nrows))
axes = axes.flatten()

for i, bio in enumerate(BIOMARKERS):
    sns.kdeplot(data=data, x=bio, hue='Diagnosis', ax=axes[i], fill=True, alpha=0.4)
    axes[i].set_title(bio)
    axes[i].set_xlabel('Volume (mm³)')
for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

plt.suptitle(f'Raw distributions — {DATASET_NAME}\nCN (0) vs Patients (1)', y=1.02)
plt.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, '01_raw_distributions.png'), dpi=150, bbox_inches='tight')
plt.close()
print('  Mean volumes (CN vs Patients):')
print(data.groupby('Diagnosis')[BIOMARKERS].mean().round(1).T.to_string())

# ══════════════════════════════════════════════════════
# STEP 3 — OLS regression and z-scoring
# ══════════════════════════════════════════════════════
print('\n[3/6] OLS regression on CN subjects and z-scoring...')
cn              = data[cn_mask].copy()
zdata           = data.copy()
normative_stats = {}
rsquared_vals   = {}

for bio in BIOMARKERS:
    formula   = f'Q("{bio}") ~ Age + Sex + Headsize + APOE4 + YearsEducation'
    mod       = smf.ols(formula, data=cn).fit()
    pred_all  = mod.predict(data[COVARIATES])
    pred_cn   = mod.predict(cn[COVARIATES])
    resid_all = data[bio] - pred_all
    resid_cn  = cn[bio]   - pred_cn
    cn_mean   = resid_cn.mean()
    cn_std    = resid_cn.std()
    zdata[bio] = -1 * (resid_all - cn_mean) / cn_std
    normative_stats[bio] = {'model': mod, 'cn_mean': cn_mean, 'cn_std': cn_std}
    rsquared_vals[bio]   = mod.rsquared

print('  CN mean z-scores (should be ~0):')
print(f'  {zdata[cn_mask][BIOMARKERS].mean().round(3).to_dict()}')
print('  Patient mean z-scores (should be > 0):')
print(f'  {zdata[~cn_mask][BIOMARKERS].mean().round(3).to_dict()}')

# Z-score figures
ncols = 3
nrows = (len(BIOMARKERS) + ncols - 1) // ncols
fig, axes = plt.subplots(nrows, ncols, figsize=(15, 4 * nrows))
axes = axes.flatten()
for i, bio in enumerate(BIOMARKERS):
    sns.kdeplot(data=zdata, x=bio, hue='Diagnosis', ax=axes[i], fill=True, alpha=0.4)
    axes[i].axvline(0, ls='--', color='black', linewidth=0.8)
    axes[i].set_title(bio)
    axes[i].set_xlabel('Z-score')
for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)
plt.suptitle(f'Z-scored distributions — {DATASET_NAME}', y=1.02)
plt.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, '02_zscored_distributions.png'), dpi=150, bbox_inches='tight')
plt.close()

fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(rsquared_vals.keys(), rsquared_vals.values(), color='steelblue', alpha=0.8)
ax.set_ylabel('R-squared')
ax.set_title(f'OLS R-squared — {DATASET_NAME}')
ax.set_ylim(0, 1)
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, '03_ols_rsquared.png'), dpi=150, bbox_inches='tight')
plt.close()

cn_means  = zdata[cn_mask][BIOMARKERS].mean()
pat_means = zdata[~cn_mask][BIOMARKERS].mean()
x = np.arange(len(BIOMARKERS))
width = 0.35
fig, ax = plt.subplots(figsize=(12, 5))
ax.bar(x - width/2, cn_means,  width, label='CN',       color='steelblue', alpha=0.8)
ax.bar(x + width/2, pat_means, width, label='Patients',  color='salmon',    alpha=0.8)
ax.axhline(0, color='black', linewidth=0.8)
ax.set_xticks(x)
ax.set_xticklabels(BIOMARKERS, rotation=30, ha='right')
ax.set_ylabel('Mean Z-score')
ax.set_title(f'Z-score sanity check — {DATASET_NAME}')
ax.legend()
plt.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, '04_zscore_sanity_check.png'), dpi=150, bbox_inches='tight')
plt.close()
print('  Saved figures 01-04')

# ══════════════════════════════════════════════════════
# STEP 4 — CV fold indices
# ══════════════════════════════════════════════════════
print(f'\n[4/6] Generating {N_folds}-fold stratified CV indices...')
sustain_data = zdata[BIOMARKERS].values
labels       = zdata['Diagnosis'].values
cv           = sklearn.model_selection.StratifiedKFold(
                   n_splits=N_folds, shuffle=True, random_state=RANDOM_SEED)
test_idxs    = [test for _, test in cv.split(sustain_data, labels)]
test_idxs    = np.array(test_idxs, dtype='object')
print(f'  Fold sizes: {[len(t) for t in test_idxs]}')

# ══════════════════════════════════════════════════════
# STEP 5 — Save outputs
# ══════════════════════════════════════════════════════
print('\n[5/6] Saving outputs...')

zdata.to_csv(os.path.join(OUTPUT_DIR, 'zscored_data.csv'), index=False)
np.save(os.path.join(OUTPUT_DIR, 'sustain_data.npy'), sustain_data)

with open(os.path.join(OUTPUT_DIR, 'normative_stats.pkl'), 'wb') as f:
    pickle.dump(normative_stats, f)
with open(os.path.join(OUTPUT_DIR, 'cv_fold_indices.pkl'), 'wb') as f:
    pickle.dump(test_idxs, f)
with open(os.path.join(OUTPUT_DIR, 'biomarkers.pkl'), 'wb') as f:
    pickle.dump(BIOMARKERS, f)

sustain_config = {
    'N_startpoints':     N_startpoints,
    'N_S_max':           N_S_max,
    'N_iterations_MCMC': N_iterations_MCMC,
    'N_folds':           N_folds,
    'Z_vals':            Z_vals,
    'Z_max':             Z_max,
    'dataset_name':      DATASET_NAME,
    'output_folder':     SUSTAIN_OUT,
}
with open(os.path.join(OUTPUT_DIR, 'sustain_config.pkl'), 'wb') as f:
    pickle.dump(sustain_config, f)

print(f'  zscored_data.csv       ({len(zdata)} subjects)')
print(f'  sustain_data.npy       shape={sustain_data.shape}')
print(f'  normative_stats.pkl')
print(f'  cv_fold_indices.pkl    ({N_folds} folds)')
print(f'  biomarkers.pkl')
print(f'  sustain_config.pkl')
print(f'    Z_vals:\n{Z_vals}')
print(f'    Z_max: {Z_max}')

print()
print('=' * 60)
print('PHASE 1 COMPLETE')
print(f'Outputs: {OUTPUT_DIR}/')
print(f'Next:    sbatch phase2a_main_model.sh --dataset {DATASET_NAME}')
print('=' * 60)
