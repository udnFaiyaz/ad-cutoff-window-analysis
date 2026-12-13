"""
Replicate BC (noise floor): the SAME dataset compared across runs (different seeds).

Uses the bc_inputs.npz files written by 01_extract_zscoresustain_bc_inputs.py in every
dataset folder (…_run1, …_run2, …_run3). The BC / Kendall-tau / subtype-matching functions
are copied unchanged from 02_calculate_zscore_bc.py, so the numbers are directly comparable
with the cutoff and window comparisons.

For each of the 9 datasets: run1 vs run2, run1 vs run3, run2 vs run3  ->  27 values.

Optional --cross_run: the 12 comparisons of 02 (different datasets) evaluated ACROSS runs
(dataset A from run i, dataset B from run j, i != j), i.e. with independent seeds. This is the
like-for-like counterpart of the replicate BC if the datasets of a run shared one seed.

Usage:
  python 03_calculate_replicate_bc.py
  python 03_calculate_replicate_bc.py --cross_run
  python 03_calculate_replicate_bc.py --base /path/to/sustain_runs --out /path/to/output
"""

import argparse
import itertools
import os

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

parser = argparse.ArgumentParser()
parser.add_argument("--base", default="/home/woody/iwi5/iwi5428h/ADNI_1785/sustain_runs")
parser.add_argument("--out", default=None, help="output folder (default: <base>/replicate_BC)")
parser.add_argument("--runs", type=int, nargs="+", default=[1, 2, 3])
parser.add_argument("--cross_run", action="store_true",
                    help="also compare different datasets across runs (independent seeds)")
args = parser.parse_args()

BASE_DIR = args.base
OUT_DIR = args.out or os.path.join(BASE_DIR, "replicate_BC")
RUNS = args.runs
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# DATASETS (same keys as 02_calculate_zscore_bc.py)
# folder name = ADNI_{scan}_abeta{abeta}_delta{delta}_run{run}
# ============================================================
DATASETS = {
    "3T_980_90":     {"scan": "3T",   "field": "3T",   "abeta": 980,  "delta": 90},
    "3T_1000_90":    {"scan": "3T",   "field": "3T",   "abeta": 1000, "delta": 90},
    "3T_1100_90":    {"scan": "3T",   "field": "3T",   "abeta": 1100, "delta": 90},
    "3T_980_180":    {"scan": "3T",   "field": "3T",   "abeta": 980,  "delta": 180},
    "3T_1000_180":   {"scan": "3T",   "field": "3T",   "abeta": 1000, "delta": 180},
    "3T_1100_180":   {"scan": "3T",   "field": "3T",   "abeta": 1100, "delta": 180},
    "1p5T_980_180":  {"scan": "1.5T", "field": "1.5T", "abeta": 980,  "delta": 180},
    "1p5T_1000_180": {"scan": "1.5T", "field": "1.5T", "abeta": 1000, "delta": 180},
    "1p5T_1100_180": {"scan": "1.5T", "field": "1.5T", "abeta": 1100, "delta": 180},
}

COMPARISONS = [
    ("3T_980_90", "3T_1000_90"), ("3T_980_90", "3T_1100_90"), ("3T_1000_90", "3T_1100_90"),
    ("3T_980_180", "3T_1000_180"), ("3T_980_180", "3T_1100_180"), ("3T_1000_180", "3T_1100_180"),
    ("3T_980_90", "3T_980_180"), ("3T_1000_90", "3T_1000_180"), ("3T_1100_90", "3T_1100_180"),
    ("1p5T_980_180", "1p5T_1000_180"), ("1p5T_980_180", "1p5T_1100_180"),
    ("1p5T_1000_180", "1p5T_1100_180"),
]


def folder(key, run):
    d = DATASETS[key]
    return f"ADNI_{d['scan']}_abeta{d['abeta']}_delta{d['delta']}_run{run}"


def npz_path(key, run):
    return os.path.join(BASE_DIR, folder(key, run), "pipeline_data", "bc_inputs.npz")


_cache = {}


def load_dataset(key, run):
    if (key, run) not in _cache:
        data = np.load(npz_path(key, run))
        _cache[(key, run)] = {
            "position_prob": data["position_prob"],
            "ml_sequence_EM": data["ml_sequence_EM"],
            "ml_f_EM": data["ml_f_EM"],
            "event_biomarker": data["event_biomarker"],
            "event_z": data["event_z"],
            "n_subtypes": int(data["n_subtypes"]),
            "n_events": int(data["n_events"]),
        }
    return _cache[(key, run)]


# ============================================================
# FUNCTIONS COPIED UNCHANGED FROM 02_calculate_zscore_bc.py
# ============================================================
def subtype_similarity(seq_a, seq_b):
    order_a = np.argsort(seq_a)
    order_b = np.argsort(seq_b)
    tau, _ = kendalltau(order_a, order_b)
    return tau


def find_best_subtype_matching(seq_a, seq_b):
    n_a = seq_a.shape[0]
    n_b = seq_b.shape[0]
    if n_a != n_b:
        raise ValueError("This function is only for equal numbers of subtypes.")
    n = n_a
    tau_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            tau_matrix[i, j] = subtype_similarity(seq_a[i], seq_b[j])
    best_perm = None
    best_score = -np.inf
    for perm in itertools.permutations(range(n)):
        score = sum(tau_matrix[i, perm[i]] for i in range(n))
        if score > best_score:
            best_score = score
            best_perm = perm
    matching = [(i, best_perm[i]) for i in range(n)]
    return matching, tau_matrix


def event_bc(prob_a, prob_b):
    return np.sum(np.sqrt(prob_a * prob_b))


def subtype_bc(position_prob_a, position_prob_b):
    n_events = position_prob_a.shape[0]
    event_bcs = []
    for e in range(n_events):
        event_bcs.append(event_bc(position_prob_a[e], position_prob_b[e]))
    return np.mean(event_bcs), np.array(event_bcs)


def compare(key_a, run_a, key_b, run_b):
    """Same logic as compare_models() in 02, for dataset A of run_a vs dataset B of run_b."""
    A = load_dataset(key_a, run_a)
    B = load_dataset(key_b, run_b)

    if A["n_subtypes"] != B["n_subtypes"]:
        print(f"Skipping {key_a}/run{run_a} vs {key_b}/run{run_b}: "
              f"{A['n_subtypes']} vs {B['n_subtypes']} subtypes")
        return None
    if A["n_subtypes"] != 3:
        print(f"Skipping {key_a}/run{run_a} vs {key_b}/run{run_b}: not a 3-subtype comparison")
        return None
    if A["n_events"] != B["n_events"]:
        raise ValueError(f"Different number of events: {A['n_events']} vs {B['n_events']}")
    if not np.array_equal(A["event_biomarker"], B["event_biomarker"]):
        raise ValueError(f"Event biomarker definitions differ: {key_a} vs {key_b}")
    if not np.allclose(A["event_z"], B["event_z"]):
        raise ValueError(f"Event z-score definitions differ: {key_a} vs {key_b}")

    matching, tau_matrix = find_best_subtype_matching(A["ml_sequence_EM"], B["ml_sequence_EM"])

    subtype_results = []
    for subtype_a, subtype_b in matching:
        bc, _ = subtype_bc(A["position_prob"][subtype_a], B["position_prob"][subtype_b])
        subtype_results.append({
            "subtype_A": subtype_a + 1,
            "subtype_B": subtype_b + 1,
            "kendall_tau": tau_matrix[subtype_a, subtype_b],
            "BC": bc,
        })
    return {
        "n_subtypes": A["n_subtypes"],
        "overall_BC": np.mean([x["BC"] for x in subtype_results]),
        "mean_Kendall_tau": np.mean([x["kendall_tau"] for x in subtype_results]),
        "subtype_results": subtype_results,
    }


# ============================================================
# CHECK THAT ALL INPUT FILES EXIST
# ============================================================
missing = [npz_path(k, r) for k in DATASETS for r in RUNS if not os.path.exists(npz_path(k, r))]
if missing:
    raise SystemExit(
        f"{len(missing)} bc_inputs.npz file(s) missing - run 01_extract_zscoresustain_bc_inputs.py "
        f"for these runs first:\n  " + "\n  ".join(missing)
    )

# ============================================================
# 1) REPLICATES: same dataset, different runs
# ============================================================
rows, sub_rows = [], []
for key in DATASETS:
    for run_a, run_b in itertools.combinations(RUNS, 2):
        res = compare(key, run_a, key, run_b)
        if res is None:
            continue
        rows.append({"dataset": key, "run_A": run_a, "run_B": run_b,
                     "field": DATASETS[key]["field"], "abeta": DATASETS[key]["abeta"],
                     "delta": DATASETS[key]["delta"], "n_subtypes": res["n_subtypes"],
                     "overall_BC": res["overall_BC"], "mean_Kendall_tau": res["mean_Kendall_tau"]})
        for x in res["subtype_results"]:
            sub_rows.append({"dataset": key, "run_A": run_a, "run_B": run_b, **x})

rep = pd.DataFrame(rows)
rep.to_csv(os.path.join(OUT_DIR, "zscore_BC_replicates.csv"), index=False)
pd.DataFrame(sub_rows).to_csv(os.path.join(OUT_DIR, "zscore_BC_replicates_subtype_check.csv"), index=False)

g = rep.groupby("dataset", sort=False)
summary = pd.DataFrame({
    "n_pairs": g.size(),
    "BC_mean": g.overall_BC.mean(), "BC_sd": g.overall_BC.std(), "BC_min": g.overall_BC.min(),
    "tau_mean": g.mean_Kendall_tau.mean(), "tau_sd": g.mean_Kendall_tau.std(),
    "tau_min": g.mean_Kendall_tau.min(),
}).reset_index()
allrow = {"dataset": "ALL", "n_pairs": len(rep), "BC_mean": rep.overall_BC.mean(),
          "BC_sd": rep.overall_BC.std(), "BC_min": rep.overall_BC.min(),
          "tau_mean": rep.mean_Kendall_tau.mean(), "tau_sd": rep.mean_Kendall_tau.std(),
          "tau_min": rep.mean_Kendall_tau.min()}
summary = pd.concat([summary, pd.DataFrame([allrow])], ignore_index=True)
summary.to_csv(os.path.join(OUT_DIR, "zscore_BC_replicates_summary.csv"), index=False)

pd.set_option("display.width", 200)
print("\n==============================================")
print("REPLICATE BC (same dataset, different runs)")
print("==============================================\n")
print(rep[["dataset", "run_A", "run_B", "overall_BC", "mean_Kendall_tau"]].round(4).to_string(index=False))
print("\nSummary per dataset:")
print(summary.round(4).to_string(index=False))

# ============================================================
# 2) OPTIONAL: different datasets across runs (independent seeds)
# ============================================================
if args.cross_run:
    rows = []
    for key_a, key_b in COMPARISONS:
        for run_a, run_b in itertools.permutations(RUNS, 2):
            res = compare(key_a, run_a, key_b, run_b)
            if res is None:
                continue
            rows.append({"dataset_A": key_a, "dataset_B": key_b, "run_A": run_a, "run_B": run_b,
                         "field": DATASETS[key_a]["field"], "A_abeta": DATASETS[key_a]["abeta"],
                         "B_abeta": DATASETS[key_b]["abeta"], "A_delta": DATASETS[key_a]["delta"],
                         "B_delta": DATASETS[key_b]["delta"], "n_subtypes": res["n_subtypes"],
                         "overall_BC": res["overall_BC"], "mean_Kendall_tau": res["mean_Kendall_tau"]})
    cr = pd.DataFrame(rows)
    cr.to_csv(os.path.join(OUT_DIR, "zscore_BC_crossrun.csv"), index=False)
    g = cr.groupby(["dataset_A", "dataset_B"], sort=False)
    cs = pd.DataFrame({"n_pairs": g.size(),
                       "BC_mean": g.overall_BC.mean(), "BC_sd": g.overall_BC.std(),
                       "tau_mean": g.mean_Kendall_tau.mean(), "tau_sd": g.mean_Kendall_tau.std()}).reset_index()
    cs.to_csv(os.path.join(OUT_DIR, "zscore_BC_crossrun_summary.csv"), index=False)
    print("\n==============================================")
    print("CROSS-RUN COMPARISONS (A from run i, B from run j, i != j)")
    print("==============================================\n")
    print(cs.round(4).to_string(index=False))

print(f"\nSaved to: {OUT_DIR}")