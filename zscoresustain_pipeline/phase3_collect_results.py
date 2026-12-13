"""
Phase 3 — Collect CV Results, Select Optimal Subtypes, Plot, and Stage Subjects
=================================================================================

3T-only version of the original Phase 3A workflow.

This script:
  1. Loads the saved 3T dataset/configuration.
  2. Computes CVIC across all subtype counts and selects the optimal N.
  3. Saves the combined CV results and CVIC/log-likelihood figure.
  4. Plots the positional variance diagram from the optimal FULL model.
  5. Plots CROSS-VALIDATED positional variance diagrams for every subtype count.
  6. Stages all subjects using the optimal full model, including probabilities.
  7. Produces the original stage-distribution and subtype-confidence figures.
  8. Saves the staged trainval CSV.

Nothing here is specific to 1.5T; the script operates on whichever dataset name
is supplied, with the intended primary run being the 3T dataset.

Usage:
  python phase3_collect_results.py --dataset ADNI_3T_abeta980_delta180
"""

import os
import argparse
import pickle

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pylab
import seaborn as sns
import pySuStaIn


# ============================================================================
# PATHS
# ============================================================================
BASE_DIR = '/home/woody/iwi5/iwi5428h/ADNI_1785/sustain_runs'

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', required=True)
args = parser.parse_args()

DATASET_NAME = args.dataset
PIPELINE_DIR = os.path.join(BASE_DIR, DATASET_NAME, 'pipeline_data')
FIGURES_DIR = os.path.join(PIPELINE_DIR, 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)


print('=' * 60)
print('PHASE 3 — Collect CV Results, Plot, and Stage Subjects')
print(f'  Dataset: {DATASET_NAME}')
print('=' * 60)


# ============================================================================
# STEP 1 — LOAD CONFIGS AND DATA + COMPUTE CVIC
# ============================================================================
print('\n[1/7] Loading configs/data and computing CVIC...')

with open(os.path.join(PIPELINE_DIR, 'sustain_config.pkl'), 'rb') as f:
    cfg = pickle.load(f)

with open(os.path.join(PIPELINE_DIR, 'biomarkers.pkl'), 'rb') as f:
    biomarkers = pickle.load(f)

N_S_max = cfg['N_S_max']
N_folds = cfg['N_folds']
dataset_name = cfg['dataset_name']
output_folder = cfg['output_folder']
Z_vals = cfg['Z_vals']
Z_max = cfg['Z_max']
N_startpoints = cfg['N_startpoints']
N_iterations_MCMC = cfg['N_iterations_MCMC']

sustain_data = np.load(os.path.join(PIPELINE_DIR, 'sustain_data.npy'))
zdata = pd.read_csv(os.path.join(PIPELINE_DIR, 'zscored_data.csv'))

with open(os.path.join(PIPELINE_DIR, 'cv_fold_indices.pkl'), 'rb') as f:
    test_idxs = pickle.load(f)

print(f'  Subjects:           {len(zdata)}')
print(f'  Biomarkers:         {biomarkers}')
print(f'  N_S_max:            {N_S_max}')
print(f'  N_folds:            {N_folds}')

# Check that all fold pickles exist before CVIC calculation.
missing_folds = []
for s in range(N_S_max):
    for fold in range(N_folds):
        pkl_path = os.path.join(
            output_folder,
            'pickle_files',
            f'{dataset_name}_fold{fold}_subtype{s}.pickle'
        )
        if not os.path.exists(pkl_path):
            missing_folds.append(f'fold{fold}_subtype{s}')

if missing_folds:
    print(f'  WARNING: missing fold pickles: {missing_folds}')
    print('  CVIC will be computed from available saved fold results.')

# Initialise SuStaIn only to calculate CVIC from the saved fold results.
sustain_input = pySuStaIn.ZscoreSustain(
    sustain_data,
    Z_vals,
    Z_max,
    biomarkers,
    N_startpoints,
    N_S_max,
    N_iterations_MCMC,
    output_folder,
    dataset_name,
    False
)

CVIC, loglike_matrix = sustain_input.cross_validate_sustain_model(test_idxs)

print('\n  CVIC per subtype model (lower = better):')
for i, c in enumerate(CVIC):
    print(f'    {i + 1} subtype(s): CVIC = {c:.2f}')

N_S_optimal = int(np.argmin(CVIC)) + 1
if N_S_optimal > 1 and (CVIC[N_S_optimal - 2] - CVIC[N_S_optimal - 1]) <= 10:
    N_S_optimal -= 1
print(f'\n  Optimal number of subtypes: {N_S_optimal}')

# Save combined CV results, as in the original Phase 3A workflow.
cv_combined = {
    'CVIC': CVIC,
    'loglike_matrix': loglike_matrix,
    'N_S_optimal': N_S_optimal,
}

with open(os.path.join(PIPELINE_DIR, 'cv_combined.pkl'), 'wb') as f:
    pickle.dump(cv_combined, f)

print('  Saved cv_combined.pkl')


# ============================================================================
# STEP 2 — FIGURE 1: CVIC + TEST LOG-LIKELIHOOD
# ============================================================================
print('\n[2/7] Plotting CVIC and test log-likelihood...')

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(np.arange(1, N_S_max + 1), CVIC, marker='o')
axes[0].axvline(
    N_S_optimal,
    ls='--',
    color='red',
    linewidth=0.8,
    label=f'Optimal = {N_S_optimal}'
)
axes[0].set_xlabel('Number of subtypes')
axes[0].set_ylabel('CVIC (lower = better)')
axes[0].set_title('CVIC — choose lowest')
axes[0].set_xticks(np.arange(1, N_S_max + 1))
axes[0].legend()

df_loglike = pd.DataFrame(
    loglike_matrix,
    columns=[f's_{i}' for i in range(N_S_max)]
)
df_loglike.boxplot(ax=axes[1], grid=False)

for i in range(N_S_max):
    y = df_loglike[[f's_{i}']]
    x = np.random.normal(1 + i, 0.04, size=len(y))
    pylab.plot(x, y, 'r.', alpha=0.2)

axes[1].set_xticklabels([f'{i + 1} subtype(s)' for i in range(N_S_max)])
axes[1].set_ylabel('Log likelihood (higher = better)')
axes[1].set_title('Test set log-likelihood across folds')

plt.tight_layout()
fig.savefig(
    os.path.join(FIGURES_DIR, '07_cvic_plot.png'),
    dpi=150,
    bbox_inches='tight'
)
plt.close(fig)
print('  Saved 07_cvic_plot.png')


# ============================================================================
# STEP 3 — LOAD OPTIMAL FULL MODEL
# ============================================================================
print(f'\n[3/7] Loading full model (optimal: {N_S_optimal} subtypes)...')

optimal_pickle = os.path.join(
    output_folder,
    'pickle_files',
    f'{dataset_name}_subtype{N_S_optimal - 1}.pickle'
)

if not os.path.exists(optimal_pickle):
    raise FileNotFoundError(
        f'Missing full model pickle: {optimal_pickle}\n'
        f'Ensure the full Phase 2 model completed successfully.'
    )

with open(optimal_pickle, 'rb') as f:
    optimal_pk = pickle.load(f)

samples_sequence = optimal_pk['samples_sequence']
samples_f = optimal_pk['samples_f']
M = len(zdata)

print(f'  samples_sequence shape: {samples_sequence.shape}')
print(f'  samples_f shape:        {samples_f.shape}')


# ============================================================================
# STEP 4 — POSITIONAL VARIANCE DIAGRAMS
# ============================================================================
print('\n[4/7] Plotting positional variance diagrams...')

# Font sizes for the positional variance diagrams
AXIS_LABEL_SIZE = 10
TICK_LABEL_SIZE = 9
TITLE_SIZE = 12

# --------------------------------------------------------------------------
# Full-model positional variance: ONLY the optimal subtype count.
# --------------------------------------------------------------------------
figs, axs = pySuStaIn.ZscoreSustain.plot_positional_var(
    samples_sequence,
    samples_f,
    M,
    Z_vals=sustain_input.Z_vals,
    biomarker_labels=biomarkers
)

fig_full = figs[0]

# Reduce label/tick font sizes without changing the underlying plot.
for ax in fig_full.axes:
    ax.tick_params(
        axis='both',
        which='major',
        labelsize=TICK_LABEL_SIZE
    )

    ax.tick_params(
        axis='both',
        which='minor',
        labelsize=TICK_LABEL_SIZE
    )

    ax.xaxis.label.set_size(AXIS_LABEL_SIZE)
    ax.yaxis.label.set_size(AXIS_LABEL_SIZE)

# Keep the overall figure reasonably large.
fig_full.set_size_inches(
    max(12, 4.0 * N_S_optimal),
    9.0
)

fig_full.suptitle(
    f'Positional variance — {N_S_optimal} subtypes (full model)',
    fontsize=TITLE_SIZE,
    y=0.98
)

if N_S_optimal == 4:
    fig_full.tight_layout(
        rect=[0.03, 0.05, 0.995, 0.94],
        pad=0.5,
        w_pad=0.3,
        h_pad=0.5
    )
    fig_full.subplots_adjust(hspace=0.2)
else:
    fig_full.tight_layout(
        rect=[0.03, 0.05, 0.995, 0.94],
        pad=0.5,
        w_pad=0.3,
        h_pad=0.5
    )

fig_full.savefig(
    os.path.join(
        FIGURES_DIR,
        f'08_positional_variance_full_{N_S_optimal}subtypes.png'
    ),
    dpi=150,
    bbox_inches='tight'
)

plt.close('all')

print(
    f'  Saved 08_positional_variance_full_{N_S_optimal}subtypes.png'
)

# --------------------------------------------------------------------------
# Cross-validated positional variance: ALL subtype counts.
# --------------------------------------------------------------------------
for i in range(N_S_max):

    n_subtypes = i + 1

    figs_cv = sustain_input.combine_cross_validated_sequences(
        n_subtypes,
        N_folds
    )

    # Match the different pySuStaIn return forms.
    if isinstance(figs_cv, tuple):
        if isinstance(figs_cv[0], list):
            fig_cv = figs_cv[0][0]
        else:
            fig_cv = figs_cv[0]

    elif isinstance(figs_cv, list):
        fig_cv = figs_cv[0]

    else:
        fig_cv = plt.gcf()

    # --------------------------------------------------------------
    # Reduce axis/tick label sizes.
    # --------------------------------------------------------------
    for ax in fig_cv.axes:
        ax.tick_params(
            axis='both',
            which='major',
            labelsize=TICK_LABEL_SIZE
        )

        ax.tick_params(
            axis='both',
            which='minor',
            labelsize=TICK_LABEL_SIZE
        )

        ax.xaxis.label.set_size(AXIS_LABEL_SIZE)
        ax.yaxis.label.set_size(AXIS_LABEL_SIZE)

    # --------------------------------------------------------------
    # Increase canvas size without creating huge gaps.
    # --------------------------------------------------------------
    fig_cv.set_size_inches(
        max(12, 4.0 * n_subtypes),
        9.0
    )

    fig_cv.suptitle(
        f'Positional variance — {n_subtypes} subtype(s) '
        f'(cross-validated)',
        fontsize=TITLE_SIZE,
        y=0.98
    )

    if n_subtypes == 4:
        fig_cv.tight_layout(
            rect=[0.03, 0.05, 0.995, 0.94],
            pad=0.5,
            w_pad=0.3,
            h_pad=0.5
        )
        fig_cv.subplots_adjust(hspace=0.2)
    else:
        fig_cv.tight_layout(
            rect=[0.03, 0.05, 0.995, 0.94],
            pad=0.5,
            w_pad=0.3,
            h_pad=0.5
        )

    fig_cv.savefig(
        os.path.join(
            FIGURES_DIR,
            f'09_positional_variance_cv_{n_subtypes}subtypes.png'
        ),
        dpi=150,
        bbox_inches='tight'
    )

    plt.close(fig_cv)
    plt.close('all')

    print(
        f'  Saved 09_positional_variance_cv_{n_subtypes}subtypes.png'
    )

# ============================================================================
# STEP 5 — STAGE ALL SUBJECTS USING OPTIMAL FULL MODEL
# ============================================================================
print(f'\n[5/7] Staging subjects using full model ({N_S_optimal} subtypes)...')

ml_subtype = optimal_pk['ml_subtype']
prob_ml_subtype = optimal_pk['prob_ml_subtype']
ml_stage = optimal_pk['ml_stage']
prob_ml_stage = optimal_pk['prob_ml_stage']
prob_subtype = optimal_pk['prob_subtype']
prob_stage = optimal_pk.get('prob_stage', None)
prob_subtype_stage = optimal_pk['prob_subtype_stage']

# Start from the full z-scored dataset so all original columns are retained.
staged = zdata.copy()

# SuStaIn subtype labels are stored 0-indexed in the pickle; convert to 1-indexed.
staged['ml_subtype'] = ml_subtype.astype(int) + 1
staged['prob_ml_subtype'] = prob_ml_subtype
staged['ml_stage'] = ml_stage.astype(int)
staged['prob_ml_stage'] = prob_ml_stage

# Healthy/CN subjects at stage 0 have no disease subtype assignment.
staged.loc[staged['ml_stage'] == 0, 'ml_subtype'] = 0

# Keep subtype probabilities, as in the original Phase 3A workflow.
for i in range(N_S_optimal):
    staged[f'prob_S{i + 1}'] = prob_subtype[:, i]

print('  Subtype counts:')
print(staged['ml_subtype'].value_counts().sort_index().to_string())

if 'Diagnosis' in staged.columns:
    print('\n  Mean stage by diagnosis:')
    print(staged.groupby('Diagnosis')['ml_stage'].mean().round(2).to_string())

    cn_stage0 = (
        staged.loc[staged['Diagnosis'] == 0, 'ml_stage'] == 0
    ).mean()
    print(f'\n  CN subjects at Stage 0 (%): {100 * cn_stage0:.1f}')


# ============================================================================
# STEP 6 — SANITY-CHECK FIGURES
# ============================================================================
print('\n[6/7] Saving sanity-check figures...')

# Figure 3a: Stage distribution by diagnosis, patients only.
if 'Diagnosis' in staged.columns:
    patients_only = staged[staged['ml_subtype'] > 0]

    fig, ax = plt.subplots(figsize=(10, 4))
    sns.histplot(
        data=patients_only,
        x='ml_stage',
        hue='Diagnosis',
        bins=20,
        ax=ax
    )
    ax.set_title('Stage distribution by diagnosis (patients only)')
    ax.set_xlabel('SuStaIn stage')
    fig.savefig(
        os.path.join(FIGURES_DIR, '10_stage_distribution.png'),
        dpi=150,
        bbox_inches='tight'
    )
    plt.close(fig)
    print('  Saved 10_stage_distribution.png')

    # Figure 3b: One panel per subtype, matching the original script.
    n_sub = N_S_optimal
    fig, axes = plt.subplots(
        1,
        n_sub,
        figsize=(6 * n_sub, 4),
        sharey=True
    )

    if n_sub == 1:
        axes = [axes]

    for s_idx, ax in enumerate(axes):
        sub_mask = staged['ml_subtype'] == (s_idx + 1)
        sns.histplot(
            data=staged[sub_mask],
            x='ml_stage',
            hue='Diagnosis',
            bins=20,
            ax=ax
        )
        ax.set_title(f'Subtype {s_idx + 1}')
        ax.set_xlabel('SuStaIn stage')

    plt.suptitle('Stage distribution by diagnosis per subtype', y=1.02)
    plt.tight_layout()
    fig.savefig(
        os.path.join(FIGURES_DIR, '11_stage_distribution_by_subtype.png'),
        dpi=150,
        bbox_inches='tight'
    )
    plt.close(fig)
    print('  Saved 11_stage_distribution_by_subtype.png')

# Figure 4: Subtype assignment confidence vs stage.
plot_data = staged[staged['ml_subtype'] > 0].copy()

fig, ax = plt.subplots(figsize=(12, 4))
for s_idx in range(1, N_S_optimal + 1):
    sub_data = plot_data[plot_data['ml_subtype'] == s_idx]
    stage_means = sub_data.groupby('ml_stage')['prob_ml_subtype'].mean()
    ax.plot(
        stage_means.index,
        stage_means.values,
        marker='o',
        label=f'Subtype {s_idx}',
        alpha=0.8
    )

ax.axhline(0.5, ls='--', color='k', linewidth=0.8)
ax.set_ylim(0, 1)
ax.set_xlabel('SuStaIn stage')
ax.set_ylabel('Mean probability of assigned subtype')
ax.set_title('Subtype assignment confidence vs stage')
ax.legend()
plt.tight_layout()
fig.savefig(
    os.path.join(FIGURES_DIR, '12_subtype_confidence.png'),
    dpi=150,
    bbox_inches='tight'
)
plt.close(fig)
print('  Saved 12_subtype_confidence.png')


# ============================================================================
# STEP 7 — SAVE STAGED DATA
# ============================================================================
print('\n[7/7] Saving staged results...')

# Full staged CSV with dataset name
output_csv = os.path.join(PIPELINE_DIR, f'{DATASET_NAME}_staged.csv')
staged.to_csv(output_csv, index=False)
print(f'  Saved {DATASET_NAME}_staged.csv ({len(staged)} subjects)')

# Slim staged_subjects.csv for compatibility
staged[['SubjectID', 'Diagnosis', 'ml_subtype', 'prob_ml_subtype', 'ml_stage', 'prob_ml_stage']].to_csv(
    os.path.join(PIPELINE_DIR, 'staged_subjects.csv'), index=False
)
print(f'  Saved staged_subjects.csv ({len(staged)} subjects)')

# CVIC summary CSV
cvic_df = pd.DataFrame({
    'N_subtypes': range(1, N_S_max + 1),
    'CVIC':       CVIC
})
cvic_df.to_csv(os.path.join(PIPELINE_DIR, 'cvic_results.csv'), index=False)
print(f'  Saved cvic_results.csv')

print()
print('=' * 60)
print('PHASE 3 COMPLETE')
print(f'  Optimal subtypes: {N_S_optimal}')
print(f'  CVIC results:     {PIPELINE_DIR}/cvic_results.csv')
print(f'  Staged data:      {output_csv}')
print(f'  Figures:          {FIGURES_DIR}/')
print('=' * 60)