import os
import pickle
import numpy as np


# ============================================================
# CHANGE THIS
# ============================================================
BASE_DIR = "/home/woody/iwi5/iwi5428h/ADNI_1785/sustain_runs"

# Put the exact dataset folder names here.
# Example:
DATASETS = [
    "ADNI_3T_abeta980_delta90_run3",
    "ADNI_3T_abeta1000_delta90_run3",
    "ADNI_3T_abeta1100_delta90_run3",
    "ADNI_3T_abeta980_delta180_run3",
    "ADNI_3T_abeta1000_delta180_run3",
    "ADNI_3T_abeta1100_delta180_run3",
    "ADNI_1.5T_abeta980_delta180_run3",
    "ADNI_1.5T_abeta1000_delta180_run3",
    "ADNI_1.5T_abeta1100_delta180_run3",
]


def extract_dataset(dataset_name):

    pipeline_dir = os.path.join(
        BASE_DIR,
        dataset_name,
        "pipeline_data"
    )

    # --------------------------------------------------------
    # Load configuration
    # --------------------------------------------------------
    with open(
        os.path.join(pipeline_dir, "sustain_config.pkl"), "rb"
    ) as f:
        cfg = pickle.load(f)

    with open(
        os.path.join(pipeline_dir, "cv_combined.pkl"), "rb"
    ) as f:
        cv = pickle.load(f)

    # --------------------------------------------------------
    # Optimal number of subtypes from the full model
    # --------------------------------------------------------
    n_subtypes = int(cv["N_S_optimal"])

    output_folder = cfg["output_folder"]

    pickle_path = os.path.join(
        output_folder,
        "pickle_files",
        f"{dataset_name}_subtype{n_subtypes - 1}.pickle"
    )

    print("\n--------------------------------------------")
    print("Dataset:", dataset_name)
    print("Optimal subtypes:", n_subtypes)
    print("Loading:", pickle_path)

    # --------------------------------------------------------
    # Load only this dataset's large pickle
    # --------------------------------------------------------
    with open(pickle_path, "rb") as f:
        pk = pickle.load(f)

    samples_sequence = pk["samples_sequence"]
    ml_sequence_EM = pk["ml_sequence_EM"]
    ml_f_EM = pk["ml_f_EM"]

    n_subtypes_loaded, n_events, n_mcmc = samples_sequence.shape

    print("Events:", n_events)
    print("MCMC samples:", n_mcmc)

    # --------------------------------------------------------
    # Convert MCMC sequences into event-position probabilities
    #
    # position_prob[s, e, k] =
    # P(event e is at position k | subtype s)
    # --------------------------------------------------------
    position_prob = np.zeros(
        (n_subtypes_loaded, n_events, n_events),
        dtype=np.float32
    )

    for s in range(n_subtypes_loaded):

        for e in range(n_events):

            positions = samples_sequence[s, e, :].astype(np.int64)

            counts = np.bincount(
                positions,
                minlength=n_events
            )

            position_prob[s, e, :] = (
                counts.astype(np.float32) / float(n_mcmc)
            )

    # --------------------------------------------------------
    # Extract event metadata
    # --------------------------------------------------------
    Z_vals = cfg["Z_vals"]

    stage_zscore = Z_vals.T.flatten()

    event_indices = np.nonzero(stage_zscore)[0]

    event_z = stage_zscore[event_indices]

    biomarkers = pickle.load(
        open(os.path.join(pipeline_dir, "biomarkers.pkl"), "rb")
    )

    n_biomarkers = len(biomarkers)
    num_zscores = Z_vals.shape[1]

    stage_biomarker_index = np.tile(
        np.arange(n_biomarkers),
        (num_zscores,)
    ).flatten()

    event_biomarker = stage_biomarker_index[event_indices]

    # --------------------------------------------------------
    # Sanity checks
    # --------------------------------------------------------
    assert position_prob.shape == (
        n_subtypes_loaded,
        n_events,
        n_events
    )

    row_sums = position_prob.sum(axis=2)

    if not np.allclose(row_sums, 1.0, atol=1e-5):
        raise ValueError(
            "Position probabilities do not sum to 1."
        )

    # --------------------------------------------------------
    # Save compact file
    # --------------------------------------------------------
    output_path = os.path.join(
        pipeline_dir,
        "bc_inputs.npz"
    )

    np.savez_compressed(
        output_path,
        position_prob=position_prob,
        ml_sequence_EM=ml_sequence_EM,
        ml_f_EM=ml_f_EM,
        event_biomarker=event_biomarker,
        event_z=event_z,
        n_subtypes=n_subtypes_loaded,
        n_events=n_events
    )

    print("Saved:", output_path)
    print("Position probability shape:", position_prob.shape)

    # Delete large arrays before moving to next dataset
    del pk
    del samples_sequence
    del position_prob


# ============================================================
# RUN
# ============================================================

for dataset in DATASETS:
    extract_dataset(dataset)

print("\nDONE.")