import os
import itertools
import numpy as np
import pandas as pd
from scipy.stats import kendalltau


# ============================================================
# CHANGE THIS
# ============================================================
BASE_DIR = "/home/woody/iwi5/iwi5428h/ADNI_1785/sustain_runs"


# ============================================================
# DATASET INFORMATION
#
# Change the names to exactly match your folder names.
# ============================================================

DATASETS = {
    "3T_980_90": {
        "folder": "ADNI_3T_abeta980_delta90_run3",
        "field": "3T",
        "abeta": 980,
        "delta": 90,
    },

    "3T_1000_90": {
        "folder": "ADNI_3T_abeta1000_delta90_run3",
        "field": "3T",
        "abeta": 1000,
        "delta": 90,
    },

    "3T_1100_90": {
        "folder": "ADNI_3T_abeta1100_delta90_run3",
        "field": "3T",
        "abeta": 1100,
        "delta": 90,
    },

    "3T_980_180": {
        "folder": "ADNI_3T_abeta980_delta180_run3",
        "field": "3T",
        "abeta": 980,
        "delta": 180,
    },

    "3T_1000_180": {
        "folder": "ADNI_3T_abeta1000_delta180_run3",
        "field": "3T",
        "abeta": 1000,
        "delta": 180,
    },

    "3T_1100_180": {
        "folder": "ADNI_3T_abeta1100_delta180_run3",
        "field": "3T",
        "abeta": 1100,
        "delta": 180,
    },

    "1p5T_980_180": {
        "folder": "ADNI_1.5T_abeta980_delta180_run3",
        "field": "1.5T",
        "abeta": 980,
        "delta": 180,
    },

    "1p5T_1000_180": {
        "folder": "ADNI_1.5T_abeta1000_delta180_run3",
        "field": "1.5T",
        "abeta": 1000,
        "delta": 180,
    },

    "1p5T_1100_180": {
        "folder": "ADNI_1.5T_abeta1100_delta180_run3",
        "field": "1.5T",
        "abeta": 1100,
        "delta": 180,
    },
}


# ============================================================
# LOAD COMPACT DATA
# ============================================================

def load_dataset(dataset_key):

    info = DATASETS[dataset_key]

    path = os.path.join(
        BASE_DIR,
        info["folder"],
        "pipeline_data",
        "bc_inputs.npz"
    )

    data = np.load(path)

    return {
        "position_prob": data["position_prob"],
        "ml_sequence_EM": data["ml_sequence_EM"],
        "ml_f_EM": data["ml_f_EM"],
        "event_biomarker": data["event_biomarker"],
        "event_z": data["event_z"],
        "n_subtypes": int(data["n_subtypes"]),
        "n_events": int(data["n_events"]),
    }


# ============================================================
# KENDALL-TAU SUBTYPE MATCHING
# ============================================================

def subtype_similarity(seq_a, seq_b):

    """
    Calculate Kendall tau between two subtype progression orders.

    seq_a and seq_b contain the estimated position of each event.
    """

    order_a = np.argsort(seq_a)
    order_b = np.argsort(seq_b)

    tau, _ = kendalltau(order_a, order_b)

    return tau


def find_best_subtype_matching(seq_a, seq_b):

    """
    For 3-subtype models, test all possible subtype assignments
    and choose the assignment with the largest total Kendall tau.

    Returns:
        best_matching
        tau_matrix
    """

    n_a = seq_a.shape[0]
    n_b = seq_b.shape[0]

    if n_a != n_b:
        raise ValueError(
            "This function is only for equal numbers of subtypes."
        )

    n = n_a

    # --------------------------------------------------------
    # Kendall tau matrix
    # --------------------------------------------------------

    tau_matrix = np.zeros((n, n))

    for i in range(n):

        for j in range(n):

            tau_matrix[i, j] = subtype_similarity(
                seq_a[i],
                seq_b[j]
            )

    # --------------------------------------------------------
    # Find permutation giving maximum total tau
    # --------------------------------------------------------

    best_perm = None
    best_score = -np.inf

    for perm in itertools.permutations(range(n)):

        score = sum(
            tau_matrix[i, perm[i]]
            for i in range(n)
        )

        if score > best_score:

            best_score = score
            best_perm = perm

    matching = [
        (i, best_perm[i])
        for i in range(n)
    ]

    return matching, tau_matrix


# ============================================================
# BHATTACHARYYA COEFFICIENT
# ============================================================

def event_bc(prob_a, prob_b):

    """
    Bhattacharyya coefficient between two discrete
    event-position probability distributions.
    """

    return np.sum(
        np.sqrt(prob_a * prob_b)
    )


def subtype_bc(position_prob_a, position_prob_b):

    """
    BC between two complete subtype progression patterns.

    Averages event-level BC over all events.
    """

    n_events = position_prob_a.shape[0]

    event_bcs = []

    for e in range(n_events):

        bc = event_bc(
            position_prob_a[e],
            position_prob_b[e]
        )

        event_bcs.append(bc)

    return np.mean(event_bcs), np.array(event_bcs)


# ============================================================
# COMPLETE MODEL COMPARISON
# ============================================================

def compare_models(dataset_a, dataset_b):

    A = load_dataset(dataset_a)
    B = load_dataset(dataset_b)

    # --------------------------------------------------------
    # Check number of subtypes
    # --------------------------------------------------------

    if A["n_subtypes"] != B["n_subtypes"]:

        print(
            f"Skipping {dataset_a} vs {dataset_b}: "
            f"{A['n_subtypes']} vs {B['n_subtypes']} subtypes"
        )

        return None

    # We only want the primary 3-vs-3 analysis
    if A["n_subtypes"] != 3:

        print(
            f"Skipping {dataset_a} vs {dataset_b}: "
            f"not a 3-subtype comparison"
        )

        return None

    # --------------------------------------------------------
    # Check event definitions
    # --------------------------------------------------------

    if A["n_events"] != B["n_events"]:

        raise ValueError(
            f"Different number of events: "
            f"{A['n_events']} vs {B['n_events']}"
        )

    if not np.array_equal(
        A["event_biomarker"],
        B["event_biomarker"]
    ):

        raise ValueError(
            f"Event biomarker definitions differ: "
            f"{dataset_a} vs {dataset_b}"
        )

    if not np.allclose(
        A["event_z"],
        B["event_z"]
    ):

        raise ValueError(
            f"Event z-score definitions differ: "
            f"{dataset_a} vs {dataset_b}"
        )

    # --------------------------------------------------------
    # Match subtypes
    # --------------------------------------------------------

    matching, tau_matrix = find_best_subtype_matching(
        A["ml_sequence_EM"],
        B["ml_sequence_EM"]
    )

    # --------------------------------------------------------
    # Calculate BC for matched subtypes
    # --------------------------------------------------------

    subtype_results = []

    for subtype_a, subtype_b in matching:

        bc, event_bcs = subtype_bc(
            A["position_prob"][subtype_a],
            B["position_prob"][subtype_b]
        )

        tau = tau_matrix[subtype_a, subtype_b]

        subtype_results.append({
            "subtype_A": subtype_a + 1,
            "subtype_B": subtype_b + 1,
            "kendall_tau": tau,
            "BC": bc
        })

    # --------------------------------------------------------
    # Overall BC
    # --------------------------------------------------------

    overall_bc = np.mean([
        x["BC"]
        for x in subtype_results
    ])

    mean_tau = np.mean([
        x["kendall_tau"]
        for x in subtype_results
    ])

    return {
        "dataset_A": dataset_a,
        "dataset_B": dataset_b,
        "field": DATASETS[dataset_a]["field"],
        "A_abeta": DATASETS[dataset_a]["abeta"],
        "B_abeta": DATASETS[dataset_b]["abeta"],
        "A_delta": DATASETS[dataset_a]["delta"],
        "B_delta": DATASETS[dataset_b]["delta"],
        "n_subtypes": A["n_subtypes"],
        "overall_BC": overall_bc,
        "mean_Kendall_tau": mean_tau,
        "subtype_results": subtype_results
    }


# ============================================================
# DEFINE ONLY THE COMPARISONS WE ACTUALLY WANT
# ============================================================

COMPARISONS = [

    # --------------------------------------------------------
    # 3T: Aβ threshold sensitivity at ±90
    # --------------------------------------------------------

    ("3T_980_90", "3T_1000_90"),
    ("3T_980_90", "3T_1100_90"),
    ("3T_1000_90", "3T_1100_90"),

    # --------------------------------------------------------
    # 3T: Aβ threshold sensitivity at ±180
    # --------------------------------------------------------

    ("3T_980_180", "3T_1000_180"),
    ("3T_980_180", "3T_1100_180"),
    ("3T_1000_180", "3T_1100_180"),

    # --------------------------------------------------------
    # 3T: temporal-window sensitivity
    # --------------------------------------------------------

    ("3T_980_90", "3T_980_180"),
    ("3T_1000_90", "3T_1000_180"),
    ("3T_1100_90", "3T_1100_180"),

    # --------------------------------------------------------
    # 1.5T: Aβ threshold sensitivity at ±180
    # --------------------------------------------------------

    ("1p5T_980_180", "1p5T_1000_180"),
    ("1p5T_980_180", "1p5T_1100_180"),
    ("1p5T_1000_180", "1p5T_1100_180"),
]

# ============================================================
# RUN
# ============================================================

all_results = []
subtype_results_all = []

for dataset_a, dataset_b in COMPARISONS:

    result = compare_models(
        dataset_a,
        dataset_b
    )

    if result is None:
        continue

    all_results.append({
        "dataset_A": result["dataset_A"],
        "dataset_B": result["dataset_B"],
        "field": result["field"],
        "A_abeta": result["A_abeta"],
        "B_abeta": result["B_abeta"],
        "A_delta": result["A_delta"],
        "B_delta": result["B_delta"],
        "n_subtypes": result["n_subtypes"],
        "overall_BC": result["overall_BC"],
        "mean_Kendall_tau": result["mean_Kendall_tau"],
    })

    for x in result["subtype_results"]:

        subtype_results_all.append({
            "dataset_A": result["dataset_A"],
            "dataset_B": result["dataset_B"],
            **x
        })


# ============================================================
# SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(all_results)

subtype_df = pd.DataFrame(
    subtype_results_all
)

results_df.to_csv(
    os.path.join(BASE_DIR, "zscore_BC_results.csv"),
    index=False
)

subtype_df.to_csv(
    os.path.join(BASE_DIR, "zscore_BC_subtype_check.csv"),
    index=False
)


# ============================================================
# PRINT MAIN RESULTS
# ============================================================

print("\n==============================================")
print("MAIN BC RESULTS")
print("==============================================\n")

print(
    results_df[
        [
            "dataset_A",
            "dataset_B",
            "overall_BC",
            "mean_Kendall_tau"
        ]
    ].to_string(index=False)
)

print("\nSaved:")
print(
    os.path.join(
        BASE_DIR,
        "zscore_BC_results.csv"
    )
)

print(
    os.path.join(
        BASE_DIR,
        "zscore_BC_subtype_check.csv"
    )
)