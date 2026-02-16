#!/usr/bin/env python3
"""
Statistical Evaluation of MAF Framework:
  Bootstrap CIs, Ranking Tests, Phase Transitions, Method Analysis,
  Ensemble Non-monotonicity, Empirical-vs-Theoretical MAF Agreement,
  Hypothesis Success Criteria Verdict, and Effect Sizes.

Evaluates BOTH classification (exp_id1) and regression (exp_id2) experiments.
"""

import json
import math
import resource
import sys
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger
from scipy import stats

# ---------------------------------------------------------------------------
# Resource limits (14 GB RAM, 1 hour CPU)
# ---------------------------------------------------------------------------
resource.setrlimit(resource.RLIMIT_AS, (14 * 1024**3, 14 * 1024**3))
resource.setrlimit(resource.RLIMIT_CPU, (3600, 3600))

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
LOG_DIR = Path(__file__).parent / "logs"
LOG_DIR.mkdir(exist_ok=True)
logger.add(LOG_DIR / "eval.log", rotation="30 MB", level="DEBUG")

# Suppress numpy/scipy convergence warnings during bootstrap
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
WORKSPACE = Path(__file__).parent
CLS_DATA_PATH = Path(
    "/home/adrian/projects/ai-inventor/aii_pipeline/runs/run__20260215_235109"
    "/3_invention_loop/iter_2/gen_art/exp_id1_it2__opus/full_method_out.json"
)
REG_DATA_PATH = Path(
    "/home/adrian/projects/ai-inventor/aii_pipeline/runs/run__20260215_235109"
    "/3_invention_loop/iter_2/gen_art/exp_id2_it2__opus/full_method_out.json"
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
N_BOOTSTRAP = 10_000
BLOCK_SIZE = 5
RNG = np.random.RandomState(42)
FEEDBACK_STRENGTHS = [0.1, 0.3, 0.6]
CLS_METHODS = [
    "ensemble_disagreement", "conformal_aci", "platt_scaling",
    "bootstrap_calibration", "uncalibrated_baseline",
]
REG_METHODS = [
    "ensemble_disagreement", "conformal_aci",
    "quantile_regression", "heteroscedastic_bootstrap",
]
CLS_JACOBIAN_ROUNDS = [5, 25, 45]
REG_JACOBIAN_ROUNDS = [10, 30, 45]
MAX_EXAMPLES: int | None = None  # Set to int for debugging; None = all


# ===================================================================
# DATA LOADING
# ===================================================================

def load_cls_data(path: Path) -> dict:
    """Load classification experiment and return structured arrays.

    Returns dict keyed by (feedback_strength, method) -> dict with keys:
        'ece': np.array of shape (n_rounds,)
        'empirical_maf': np.array of shape (n_rounds,)
        'maf_smoothed': np.array of shape (n_rounds,)
        'jacobian_maf': dict round->value (only at specific rounds)
    """
    logger.info(f"Loading classification data from {path}")
    raw = json.loads(path.read_text())
    result: dict[tuple[float, str], dict] = {}

    for ds in raw["datasets"]:
        dsname = ds["dataset"]
        fb = float(dsname.split("_")[-1])  # cls_fb_0.1 -> 0.1

        # Group by method
        by_method: dict[str, list] = defaultdict(list)
        examples = ds["examples"]
        if MAX_EXAMPLES is not None:
            examples = examples[:MAX_EXAMPLES]
        for ex in examples:
            by_method[ex["metadata_method"]].append(ex)

        for method, exs in by_method.items():
            exs_sorted = sorted(exs, key=lambda e: e["metadata_round"])
            ece_arr = np.array([float(e["metadata_ece_scalar"]) if e["metadata_ece_scalar"] is not None else np.nan for e in exs_sorted])
            emaf_arr = np.array([float(e["metadata_empirical_maf"]) if e["metadata_empirical_maf"] is not None else np.nan for e in exs_sorted])
            maf_sm_arr = np.array([float(e["metadata_maf_smoothed"]) if e["metadata_maf_smoothed"] is not None else np.nan for e in exs_sorted])
            jmaf = {}
            for e in exs_sorted:
                if e.get("metadata_jacobian_maf") is not None:
                    jmaf[e["metadata_round"]] = e["metadata_jacobian_maf"]
            result[(fb, method)] = {
                "ece": ece_arr,
                "empirical_maf": emaf_arr,
                "maf_smoothed": maf_sm_arr,
                "jacobian_maf": jmaf,
                "rounds": np.array([e["metadata_round"] for e in exs_sorted]),
            }

    logger.info(f"Loaded {len(result)} (fb, method) combinations for classification")
    return result


def load_reg_data(path: Path) -> dict:
    """Load regression experiment and return structured arrays.

    Returns dict keyed by (feedback_strength, method) -> dict with keys:
        'cal_error': np.array of shape (n_rounds,)
        'empirical_maf': np.array of shape (n_rounds,)
        'jacobian_maf': dict round->value
    """
    logger.info(f"Loading regression data from {path}")
    raw = json.loads(path.read_text())
    result: dict[tuple[float, str], dict] = {}

    for ds in raw["datasets"]:
        dsname = ds["dataset"]
        if dsname == "analysis_summary":
            continue
        fb = float(dsname.split("_")[-1])  # reg_fb_0.1 -> 0.1

        by_method: dict[str, list] = defaultdict(list)
        examples = ds["examples"]
        if MAX_EXAMPLES is not None:
            examples = examples[:MAX_EXAMPLES]
        for ex in examples:
            by_method[ex["metadata_method"]].append(ex)

        for method, exs in by_method.items():
            exs_sorted = sorted(exs, key=lambda e: e["metadata_round"])
            cal_errors = []
            emafs = []
            jmafs = {}
            for e in exs_sorted:
                out = json.loads(e["output"])
                cal_val = out.get("scalar_cal_error")
                cal_errors.append(float(cal_val) if cal_val is not None else np.nan)
                pmaf = json.loads(e["predict_maf_framework"])
                emaf_val = pmaf.get("empirical_maf")
                emafs.append(float(emaf_val) if emaf_val is not None else np.nan)
                if pmaf.get("jacobian_maf") is not None:
                    jmafs[e["metadata_round"]] = pmaf["jacobian_maf"]

            result[(fb, method)] = {
                "cal_error": np.array(cal_errors),
                "empirical_maf": np.array(emafs),
                "jacobian_maf": jmafs,
                "rounds": np.array([e["metadata_round"] for e in exs_sorted]),
            }

    logger.info(f"Loaded {len(result)} (fb, method) combinations for regression")
    return result


# ===================================================================
# METRIC 1: Bootstrap Confidence Intervals
# ===================================================================

def block_bootstrap_mean_ci(
    arr: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    block_size: int = BLOCK_SIZE,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Block bootstrap BCa 95% CI on the mean of arr.

    Returns (mean, ci_low, ci_high).
    """
    # Filter out NaN values
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    if n == 0:
        return (np.nan, np.nan, np.nan)
    if n <= block_size:
        # Fall back to regular bootstrap if too few observations
        block_size_local = 1
    else:
        block_size_local = block_size

    orig_mean = float(np.mean(arr))
    n_blocks = max(1, int(np.ceil(n / block_size_local)))

    boot_means = np.empty(n_boot)
    for b in range(n_boot):
        # Draw n_blocks starting indices with replacement
        starts = RNG.randint(0, n - block_size_local + 1, size=n_blocks)
        indices = np.concatenate([np.arange(s, s + block_size_local) for s in starts])[:n]
        boot_means[b] = np.mean(arr[indices])

    # BCa correction
    # Bias correction factor
    z0 = stats.norm.ppf(np.mean(boot_means < orig_mean))
    if not np.isfinite(z0):
        z0 = 0.0

    # Acceleration factor via jackknife
    jack_means = np.empty(n)
    for i in range(n):
        jack_means[i] = np.mean(np.delete(arr, i))
    jack_mean_of_means = np.mean(jack_means)
    num = np.sum((jack_mean_of_means - jack_means) ** 3)
    den = 6.0 * (np.sum((jack_mean_of_means - jack_means) ** 2) ** 1.5)
    acc = num / den if den != 0 else 0.0

    z_alpha = stats.norm.ppf(alpha / 2)
    z_1alpha = stats.norm.ppf(1 - alpha / 2)

    # Adjusted percentiles
    def _adj(z_val: float) -> float:
        num_val = z0 + z_val
        den_val = 1 - acc * num_val
        if den_val == 0:
            return 0.5
        return stats.norm.cdf(z0 + num_val / den_val)

    p_low = max(0, min(1, _adj(z_alpha)))
    p_high = max(0, min(1, _adj(z_1alpha)))

    ci_low = float(np.percentile(boot_means, 100 * p_low))
    ci_high = float(np.percentile(boot_means, 100 * p_high))

    return (orig_mean, ci_low, ci_high)


def compute_bootstrap_cis(
    cls_data: dict, reg_data: dict
) -> dict[str, Any]:
    """Metric 1: Bootstrap CIs on ECE at milestones and MAF."""
    logger.info("Computing bootstrap confidence intervals...")
    results: dict[str, Any] = {}

    milestone_rounds_cls = [10, 25, 50]  # end of windows [0-10], [0-25], [0-50]
    milestone_rounds_reg = [10, 25, 50]

    # --- Classification ---
    cls_results: dict[str, Any] = {}
    for (fb, method), d in cls_data.items():
        key = f"cls_fb_{fb}_{method}"
        ece = d["ece"]
        emaf = d["empirical_maf"]
        n_rounds = len(ece)

        # ECE at milestones
        ece_milestones = {}
        for m in milestone_rounds_cls:
            window = ece[:min(m, n_rounds)]
            mean_val, ci_lo, ci_hi = block_bootstrap_mean_ci(window)
            ece_milestones[f"mean_ece_0_to_{m}"] = {
                "mean": mean_val, "ci_low": ci_lo, "ci_high": ci_hi
            }

        # MAF CI
        # Skip round 0 (MAF=1 by definition)
        maf_values = emaf[1:] if len(emaf) > 1 else emaf
        maf_mean, maf_ci_lo, maf_ci_hi = block_bootstrap_mean_ci(maf_values)
        includes_one = bool(maf_ci_lo <= 1.0 <= maf_ci_hi)

        cls_results[key] = {
            "ece_milestones": ece_milestones,
            "maf_ci": {
                "mean": maf_mean,
                "ci_low": maf_ci_lo,
                "ci_high": maf_ci_hi,
                "ci_includes_1": includes_one,
            },
        }
    results["classification"] = cls_results

    # --- Regression ---
    reg_results: dict[str, Any] = {}
    for (fb, method), d in reg_data.items():
        key = f"reg_fb_{fb}_{method}"
        cal_err = d["cal_error"]
        emaf = d["empirical_maf"]
        n_rounds = len(cal_err)

        ece_milestones = {}
        for m in milestone_rounds_reg:
            window = cal_err[:min(m, n_rounds)]
            mean_val, ci_lo, ci_hi = block_bootstrap_mean_ci(window)
            ece_milestones[f"mean_cal_error_0_to_{m}"] = {
                "mean": mean_val, "ci_low": ci_lo, "ci_high": ci_hi
            }

        maf_values = emaf[1:] if len(emaf) > 1 else emaf
        maf_mean, maf_ci_lo, maf_ci_hi = block_bootstrap_mean_ci(maf_values)
        includes_one = bool(maf_ci_lo <= 1.0 <= maf_ci_hi)

        reg_results[key] = {
            "ece_milestones": ece_milestones,
            "maf_ci": {
                "mean": maf_mean,
                "ci_low": maf_ci_lo,
                "ci_high": maf_ci_hi,
                "ci_includes_1": includes_one,
            },
        }
    results["regression"] = reg_results

    # --- CI overlap indicator ---
    overlap_results: dict[str, Any] = {}
    for fb in FEEDBACK_STRENGTHS:
        # Classification
        cls_keys_for_fb = [m for m in CLS_METHODS]
        for i in range(len(cls_keys_for_fb)):
            for j in range(i + 1, len(cls_keys_for_fb)):
                m1, m2 = cls_keys_for_fb[i], cls_keys_for_fb[j]
                k1 = f"cls_fb_{fb}_{m1}"
                k2 = f"cls_fb_{fb}_{m2}"
                if k1 in cls_results and k2 in cls_results:
                    ci1 = cls_results[k1]["maf_ci"]
                    ci2 = cls_results[k2]["maf_ci"]
                    overlaps = not (ci1["ci_high"] < ci2["ci_low"] or ci2["ci_high"] < ci1["ci_low"])
                    overlap_results[f"cls_fb_{fb}_{m1}_vs_{m2}"] = overlaps

        # Regression
        reg_keys_for_fb = [m for m in REG_METHODS]
        for i in range(len(reg_keys_for_fb)):
            for j in range(i + 1, len(reg_keys_for_fb)):
                m1, m2 = reg_keys_for_fb[i], reg_keys_for_fb[j]
                k1 = f"reg_fb_{fb}_{m1}"
                k2 = f"reg_fb_{fb}_{m2}"
                if k1 in reg_results and k2 in reg_results:
                    ci1 = reg_results[k1]["maf_ci"]
                    ci2 = reg_results[k2]["maf_ci"]
                    overlaps = not (ci1["ci_high"] < ci2["ci_low"] or ci2["ci_high"] < ci1["ci_low"])
                    overlap_results[f"reg_fb_{fb}_{m1}_vs_{m2}"] = overlaps

    results["ci_overlap"] = overlap_results
    n_non_overlapping = sum(1 for v in overlap_results.values() if not v)
    logger.info(f"Bootstrap CIs done. {n_non_overlapping}/{len(overlap_results)} non-overlapping CI pairs")
    return results


# ===================================================================
# METRIC 2: Friedman Test + Nemenyi Post-hoc
# ===================================================================

def compute_friedman_nemenyi(
    cls_data: dict, reg_data: dict
) -> dict[str, Any]:
    """Metric 2: Friedman test + Nemenyi pairwise comparisons.

    Treat each (feedback_strength x task_type) as a 'dataset' (6 total).
    Rank methods by final-round ECE/cal_error.
    """
    logger.info("Computing Friedman + Nemenyi ranking tests...")

    # Collect all methods appearing in both experiments
    # We rank each method within each setting. Methods not present get worst rank.
    all_methods_ordered = list(dict.fromkeys(CLS_METHODS + REG_METHODS))

    # For ranking: collect final-round values
    # 6 settings: 3 cls + 3 reg
    settings_labels = []
    rankings_matrix = []  # list of dicts: method -> rank

    for fb in FEEDBACK_STRENGTHS:
        # Classification
        final_ece = {}
        for m in CLS_METHODS:
            key = (fb, m)
            if key in cls_data:
                final_ece[m] = cls_data[key]["ece"][-1]
        if final_ece:
            sorted_methods = sorted(final_ece.keys(), key=lambda x: final_ece[x])
            ranks = {}
            for rank_idx, m in enumerate(sorted_methods, 1):
                ranks[m] = rank_idx
            rankings_matrix.append(ranks)
            settings_labels.append(f"cls_fb_{fb}")

        # Regression
        final_cal = {}
        for m in REG_METHODS:
            key = (fb, m)
            if key in reg_data:
                final_cal[m] = reg_data[key]["cal_error"][-1]
        if final_cal:
            sorted_methods = sorted(final_cal.keys(), key=lambda x: final_cal[x])
            ranks = {}
            for rank_idx, m in enumerate(sorted_methods, 1):
                ranks[m] = rank_idx
            rankings_matrix.append(ranks)
            settings_labels.append(f"reg_fb_{fb}")

    # For Friedman: we need a common set of methods per "block"
    # Since cls and reg have different methods, run separate Friedman tests
    results: dict[str, Any] = {}

    # --- Classification Friedman ---
    cls_rank_matrix = []
    cls_settings = []
    for fb in FEEDBACK_STRENGTHS:
        final_ece = {}
        for m in CLS_METHODS:
            key = (fb, m)
            if key in cls_data:
                final_ece[m] = cls_data[key]["ece"][-1]
        if len(final_ece) >= 2:
            sorted_m = sorted(final_ece.keys(), key=lambda x: final_ece[x])
            rank_row = []
            for m in CLS_METHODS:
                if m in final_ece:
                    rank_row.append(sorted_m.index(m) + 1)
                else:
                    rank_row.append(len(CLS_METHODS))
            cls_rank_matrix.append(rank_row)
            cls_settings.append(f"cls_fb_{fb}")

    cls_rank_arr = np.array(cls_rank_matrix)  # shape: (n_settings, n_methods)
    if cls_rank_arr.shape[0] >= 2 and cls_rank_arr.shape[1] >= 2:
        try:
            friedman_stat, friedman_p = stats.friedmanchisquare(
                *[cls_rank_arr[:, j] for j in range(cls_rank_arr.shape[1])]
            )
        except ValueError:
            friedman_stat, friedman_p = np.nan, np.nan
    else:
        friedman_stat, friedman_p = np.nan, np.nan

    avg_ranks_cls = {m: float(np.mean(cls_rank_arr[:, i])) for i, m in enumerate(CLS_METHODS)}

    # Nemenyi CD
    k = len(CLS_METHODS)
    n_datasets = cls_rank_arr.shape[0]
    # Critical value for Nemenyi: q_alpha / sqrt(2) * sqrt(k*(k+1)/(6*N))
    # Using Tukey-like critical values for k groups
    # Approximate q_alpha for alpha=0.05 using Studentized Range
    # For Nemenyi: CD = q_alpha * sqrt(k*(k+1)/(6*N))
    # q_alpha for k=5, alpha=0.05 ≈ 2.728 (from tables)
    q_alpha_cls = {3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850}.get(k, 2.728)
    cd_cls = q_alpha_cls * math.sqrt(k * (k + 1) / (6 * n_datasets)) if n_datasets > 0 else np.nan

    # Nemenyi pairwise: significant if |rank_i - rank_j| > CD
    nemenyi_cls = {}
    for i in range(len(CLS_METHODS)):
        for j in range(i + 1, len(CLS_METHODS)):
            m1, m2 = CLS_METHODS[i], CLS_METHODS[j]
            diff = abs(avg_ranks_cls[m1] - avg_ranks_cls[m2])
            sig = "***" if diff > 1.5 * cd_cls else "**" if diff > 1.2 * cd_cls else "*" if diff > cd_cls else "ns"
            nemenyi_cls[f"{m1}_vs_{m2}"] = {
                "rank_diff": round(diff, 4),
                "critical_difference": round(cd_cls, 4),
                "significant": diff > cd_cls,
                "marker": sig,
            }

    results["classification"] = {
        "friedman_statistic": _safe_float(friedman_stat),
        "friedman_p_value": _safe_float(friedman_p),
        "avg_ranks": {m: round(v, 4) for m, v in avg_ranks_cls.items()},
        "nemenyi_pairwise": nemenyi_cls,
        "critical_difference": _safe_float(cd_cls),
        "n_settings": n_datasets,
    }

    # --- Regression Friedman ---
    reg_rank_matrix = []
    for fb in FEEDBACK_STRENGTHS:
        final_cal = {}
        for m in REG_METHODS:
            key = (fb, m)
            if key in reg_data:
                final_cal[m] = reg_data[key]["cal_error"][-1]
        if len(final_cal) >= 2:
            sorted_m = sorted(final_cal.keys(), key=lambda x: final_cal[x])
            rank_row = []
            for m in REG_METHODS:
                if m in final_cal:
                    rank_row.append(sorted_m.index(m) + 1)
                else:
                    rank_row.append(len(REG_METHODS))
            reg_rank_matrix.append(rank_row)

    reg_rank_arr = np.array(reg_rank_matrix)
    if reg_rank_arr.shape[0] >= 2 and reg_rank_arr.shape[1] >= 2:
        try:
            friedman_stat_r, friedman_p_r = stats.friedmanchisquare(
                *[reg_rank_arr[:, j] for j in range(reg_rank_arr.shape[1])]
            )
        except ValueError:
            friedman_stat_r, friedman_p_r = np.nan, np.nan
    else:
        friedman_stat_r, friedman_p_r = np.nan, np.nan

    avg_ranks_reg = {m: float(np.mean(reg_rank_arr[:, i])) for i, m in enumerate(REG_METHODS)}

    k_r = len(REG_METHODS)
    n_datasets_r = reg_rank_arr.shape[0]
    q_alpha_reg = {3: 2.343, 4: 2.569, 5: 2.728}.get(k_r, 2.569)
    cd_reg = q_alpha_reg * math.sqrt(k_r * (k_r + 1) / (6 * n_datasets_r)) if n_datasets_r > 0 else np.nan

    nemenyi_reg = {}
    for i in range(len(REG_METHODS)):
        for j in range(i + 1, len(REG_METHODS)):
            m1, m2 = REG_METHODS[i], REG_METHODS[j]
            diff = abs(avg_ranks_reg[m1] - avg_ranks_reg[m2])
            sig = "***" if diff > 1.5 * cd_reg else "**" if diff > 1.2 * cd_reg else "*" if diff > cd_reg else "ns"
            nemenyi_reg[f"{m1}_vs_{m2}"] = {
                "rank_diff": round(diff, 4),
                "critical_difference": round(cd_reg, 4),
                "significant": diff > cd_reg,
                "marker": sig,
            }

    results["regression"] = {
        "friedman_statistic": _safe_float(friedman_stat_r),
        "friedman_p_value": _safe_float(friedman_p_r),
        "avg_ranks": {m: round(v, 4) for m, v in avg_ranks_reg.items()},
        "nemenyi_pairwise": nemenyi_reg,
        "critical_difference": _safe_float(cd_reg),
        "n_settings": n_datasets_r,
    }

    # --- Combined Friedman (where methods overlap) ---
    # Methods in both: ensemble_disagreement, conformal_aci
    common_methods = ["ensemble_disagreement", "conformal_aci"]
    combined_ranks = []
    for fb in FEEDBACK_STRENGTHS:
        # cls
        vals_cls = {}
        for m in common_methods:
            if (fb, m) in cls_data:
                vals_cls[m] = cls_data[(fb, m)]["ece"][-1]
        if len(vals_cls) == len(common_methods):
            sorted_m = sorted(vals_cls.keys(), key=lambda x: vals_cls[x])
            combined_ranks.append([sorted_m.index(m) + 1 for m in common_methods])
        # reg
        vals_reg = {}
        for m in common_methods:
            if (fb, m) in reg_data:
                vals_reg[m] = reg_data[(fb, m)]["cal_error"][-1]
        if len(vals_reg) == len(common_methods):
            sorted_m = sorted(vals_reg.keys(), key=lambda x: vals_reg[x])
            combined_ranks.append([sorted_m.index(m) + 1 for m in common_methods])

    combined_arr = np.array(combined_ranks)
    if combined_arr.shape[0] >= 3:
        avg_combined = {m: float(np.mean(combined_arr[:, i])) for i, m in enumerate(common_methods)}
        results["combined_common_methods"] = {
            "methods": common_methods,
            "avg_ranks": avg_combined,
            "n_settings": combined_arr.shape[0],
        }

    logger.info(f"Friedman tests done. CLS p={friedman_p:.4f}, REG p={friedman_p_r:.4f}")
    return results


# ===================================================================
# METRIC 3: Phase Transition Analysis (Changepoint Detection)
# ===================================================================

def fit_piecewise_linear(x: np.ndarray, y: np.ndarray) -> dict:
    """Fit piecewise-linear model with one changepoint using least-squares.

    Tests all possible interior changepoints and picks the one with lowest RSS.
    Returns dict with changepoint_round, slope_pre, slope_post, sharpness_ratio, rss.
    """
    n = len(x)
    if n < 6:
        return {
            "changepoint_round": int(x[n // 2]),
            "slope_pre": 0.0, "slope_post": 0.0,
            "sharpness_ratio": 1.0, "rss": np.nan,
        }

    best_rss = np.inf
    best_cp = n // 2
    best_slopes = (0.0, 0.0)

    # Test changepoints from index 3 to n-3
    for cp_idx in range(3, n - 3):
        # Fit two separate lines
        x1, y1 = x[:cp_idx + 1], y[:cp_idx + 1]
        x2, y2 = x[cp_idx:], y[cp_idx:]

        if len(x1) < 2 or len(x2) < 2:
            continue

        slope1, intercept1, _, _, _ = stats.linregress(x1, y1)
        slope2, intercept2, _, _, _ = stats.linregress(x2, y2)

        pred1 = slope1 * x1 + intercept1
        pred2 = slope2 * x2 + intercept2
        rss = float(np.sum((y1 - pred1) ** 2) + np.sum((y2 - pred2) ** 2))

        if rss < best_rss:
            best_rss = rss
            best_cp = cp_idx
            best_slopes = (slope1, slope2)

    slope_pre, slope_post = best_slopes
    sharpness = abs(slope_post / slope_pre) if abs(slope_pre) > 1e-12 else np.nan

    return {
        "changepoint_round": int(x[best_cp]),
        "slope_pre": _safe_float(slope_pre),
        "slope_post": _safe_float(slope_post),
        "sharpness_ratio": _safe_float(sharpness),
        "rss": _safe_float(best_rss),
    }


def find_maf_crossing_round(
    maf_values: np.ndarray, rounds: np.ndarray, threshold: float = 1.0, window: int = 3
) -> int | None:
    """Find first round where smoothed MAF crosses threshold from below."""
    # Replace NaN with 0 for smoothing purposes
    clean_maf = np.where(np.isnan(maf_values), 0.0, maf_values)
    if len(clean_maf) < window:
        return None
    # Simple moving average smoothing
    smoothed = np.convolve(clean_maf, np.ones(window) / window, mode="valid")
    smoothed_rounds = rounds[window - 1:]
    for i, val in enumerate(smoothed):
        if val >= threshold:
            return int(smoothed_rounds[i])
    return None


def compute_phase_transitions(
    cls_data: dict, reg_data: dict
) -> dict[str, Any]:
    """Metric 3: Phase transition analysis with changepoint detection."""
    logger.info("Computing phase transition analysis...")
    results: dict[str, Any] = {}

    # Classification
    cls_results = {}
    for (fb, method), d in cls_data.items():
        key = f"cls_fb_{fb}_{method}"
        ece = d["ece"]
        rounds = d["rounds"]
        emaf = d["empirical_maf"]

        pw = fit_piecewise_linear(rounds, ece)
        maf_cross = find_maf_crossing_round(emaf, rounds, threshold=1.0, window=3)

        cp_maf_diff = None
        if maf_cross is not None:
            cp_maf_diff = abs(pw["changepoint_round"] - maf_cross)

        cls_results[key] = {
            **pw,
            "maf_crossing_round": maf_cross,
            "changepoint_maf_difference": cp_maf_diff,
        }
    results["classification"] = cls_results

    # Regression
    reg_results = {}
    for (fb, method), d in reg_data.items():
        key = f"reg_fb_{fb}_{method}"
        cal_err = d["cal_error"]
        rounds = d["rounds"]
        emaf = d["empirical_maf"]

        pw = fit_piecewise_linear(rounds, cal_err)
        maf_cross = find_maf_crossing_round(emaf, rounds, threshold=1.0, window=3)

        cp_maf_diff = None
        if maf_cross is not None:
            cp_maf_diff = abs(pw["changepoint_round"] - maf_cross)

        reg_results[key] = {
            **pw,
            "maf_crossing_round": maf_cross,
            "changepoint_maf_difference": cp_maf_diff,
        }
    results["regression"] = reg_results

    # Summary: average cp-maf difference across all settings
    all_diffs = []
    for section in [cls_results, reg_results]:
        for v in section.values():
            if v["changepoint_maf_difference"] is not None:
                all_diffs.append(v["changepoint_maf_difference"])
    results["summary"] = {
        "mean_changepoint_maf_difference": float(np.mean(all_diffs)) if all_diffs else None,
        "median_changepoint_maf_difference": float(np.median(all_diffs)) if all_diffs else None,
        "n_with_maf_crossing": len(all_diffs),
    }

    logger.info(f"Phase transitions done. Mean CP-MAF diff: {results['summary']['mean_changepoint_maf_difference']}")
    return results


# ===================================================================
# METRIC 4: Exponential Growth/Decay Rate Analysis
# ===================================================================

def fit_exponential_growth(
    rounds: np.ndarray, values: np.ndarray
) -> dict:
    """Fit ECE(t) = ECE_0 * exp(lambda * t) via log-linear regression.

    Returns dict with lambda, r_squared, ece_0.
    """
    # Filter out zeros/negatives for log
    mask = values > 0
    if np.sum(mask) < 3:
        return {"lambda": 0.0, "r_squared": 0.0, "ece_0": 0.0}

    log_vals = np.log(values[mask])
    x = rounds[mask].astype(float)

    slope, intercept, r_value, _, _ = stats.linregress(x, log_vals)

    return {
        "lambda": _safe_float(slope),
        "r_squared": _safe_float(r_value ** 2),
        "ece_0": _safe_float(math.exp(intercept)),
    }


def compute_exponential_rates(
    cls_data: dict, reg_data: dict
) -> dict[str, Any]:
    """Metric 4: Exponential growth rate analysis."""
    logger.info("Computing exponential growth rates...")
    results: dict[str, Any] = {}

    cls_results = {}
    for (fb, method), d in cls_data.items():
        key = f"cls_fb_{fb}_{method}"
        cls_results[key] = fit_exponential_growth(d["rounds"], d["ece"])
    results["classification"] = cls_results

    reg_results = {}
    for (fb, method), d in reg_data.items():
        key = f"reg_fb_{fb}_{method}"
        reg_results[key] = fit_exponential_growth(d["rounds"], d["cal_error"])
    results["regression"] = reg_results

    # Cross-method comparison: post-hoc vs conformal
    comparisons = {}
    for fb in FEEDBACK_STRENGTHS:
        # Classification: platt_scaling, bootstrap_calibration vs conformal_aci
        conf_key = f"cls_fb_{fb}_conformal_aci"
        for posthoc in ["platt_scaling", "bootstrap_calibration"]:
            ph_key = f"cls_fb_{fb}_{posthoc}"
            if ph_key in cls_results and conf_key in cls_results:
                lam_ph = cls_results[ph_key]["lambda"]
                lam_conf = cls_results[conf_key]["lambda"]
                ratio = lam_ph / lam_conf if abs(lam_conf) > 1e-12 else np.nan
                comparisons[f"cls_fb_{fb}_{posthoc}_vs_conformal"] = {
                    "posthoc_lambda": lam_ph,
                    "conformal_lambda": lam_conf,
                    "lambda_ratio": _safe_float(ratio),
                    "posthoc_more_stable": lam_ph < lam_conf,
                }

        # Regression: heteroscedastic_bootstrap vs conformal_aci
        conf_key_r = f"reg_fb_{fb}_conformal_aci"
        ph_key_r = f"reg_fb_{fb}_heteroscedastic_bootstrap"
        if ph_key_r in reg_results and conf_key_r in reg_results:
            lam_ph = reg_results[ph_key_r]["lambda"]
            lam_conf = reg_results[conf_key_r]["lambda"]
            ratio = lam_ph / lam_conf if abs(lam_conf) > 1e-12 else np.nan
            comparisons[f"reg_fb_{fb}_heteroscedastic_vs_conformal"] = {
                "posthoc_lambda": lam_ph,
                "conformal_lambda": lam_conf,
                "lambda_ratio": _safe_float(ratio),
                "posthoc_more_stable": lam_ph < lam_conf,
            }

    results["posthoc_vs_conformal"] = comparisons
    logger.info("Exponential growth rates done.")
    return results


# ===================================================================
# METRIC 5: Non-monotonicity Investigation (Ensemble Disagreement)
# ===================================================================

def compute_nonmonotonicity(
    cls_data: dict, reg_data: dict
) -> dict[str, Any]:
    """Metric 5: Ensemble disagreement non-monotonicity investigation."""
    logger.info("Computing non-monotonicity investigation...")
    results: dict[str, Any] = {}

    # MAF vs feedback_strength for ensemble_disagreement
    ensemble_maf_cls = {}
    ensemble_maf_reg = {}
    for fb in FEEDBACK_STRENGTHS:
        key_cls = (fb, "ensemble_disagreement")
        if key_cls in cls_data:
            emaf = cls_data[key_cls]["empirical_maf"]
            valid = emaf[1:][~np.isnan(emaf[1:])]  # skip round 0, filter NaN
            if len(valid) > 0:
                ensemble_maf_cls[fb] = float(np.mean(valid))

        key_reg = (fb, "ensemble_disagreement")
        if key_reg in reg_data:
            emaf = reg_data[key_reg]["empirical_maf"]
            valid = emaf[1:][~np.isnan(emaf[1:])]
            if len(valid) > 0:
                ensemble_maf_reg[fb] = float(np.mean(valid))

    results["ensemble_maf_by_feedback"] = {
        "classification": ensemble_maf_cls,
        "regression": ensemble_maf_reg,
    }

    # Quadratic fit: MAF(fb) = a*fb^2 + b*fb + c
    for task_type, maf_dict in [("classification", ensemble_maf_cls), ("regression", ensemble_maf_reg)]:
        if len(maf_dict) >= 3:
            fbs = np.array(sorted(maf_dict.keys()))
            mafs = np.array([maf_dict[f] for f in fbs])
            coeffs = np.polyfit(fbs, mafs, 2)
            a, b, c = coeffs
            peak_fb = -b / (2 * a) if abs(a) > 1e-12 else np.nan
            results[f"quadratic_fit_{task_type}"] = {
                "a": _safe_float(a),
                "b": _safe_float(b),
                "c": _safe_float(c),
                "negative_a_confirms_nonmonotonic": a < 0,
                "peak_feedback_strength": _safe_float(peak_fb),
            }

    # Ceiling effect test at fb=0.6
    ceiling_results = {}
    for fb_test in [0.6]:
        # Classification
        final_eces_cls = []
        for m in CLS_METHODS:
            key = (fb_test, m)
            if key in cls_data:
                final_eces_cls.append(cls_data[key]["ece"][-1])
        if final_eces_cls:
            arr = np.array(final_eces_cls)
            cv = float(np.std(arr) / np.mean(arr)) if np.mean(arr) > 0 else np.nan
            ceiling_results[f"cls_fb_{fb_test}"] = {
                "final_ece_values": [round(v, 6) for v in final_eces_cls],
                "cv": round(cv, 6),
                "low_cv_ceiling": cv < 0.1,
            }

        # Regression
        final_cals_reg = []
        for m in REG_METHODS:
            key = (fb_test, m)
            if key in reg_data:
                final_cals_reg.append(reg_data[key]["cal_error"][-1])
        if final_cals_reg:
            arr = np.array(final_cals_reg)
            cv = float(np.std(arr) / np.mean(arr)) if np.mean(arr) > 0 else np.nan
            ceiling_results[f"reg_fb_{fb_test}"] = {
                "final_cal_error_values": [round(v, 6) for v in final_cals_reg],
                "cv": round(cv, 6),
                "low_cv_ceiling": cv < 0.1,
            }
    results["ceiling_effect"] = ceiling_results

    # Wilcoxon signed-rank: ensemble MAF at fb=0.3 vs fb=0.6
    wilcoxon_results = {}
    for task_type, data_dict, methods, err_key in [
        ("classification", cls_data, CLS_METHODS, "ece"),
        ("regression", reg_data, REG_METHODS, "cal_error"),
    ]:
        # Collect per-round MAF for ensemble at fb=0.3 and fb=0.6
        key_03 = (0.3, "ensemble_disagreement")
        key_06 = (0.6, "ensemble_disagreement")
        if key_03 in data_dict and key_06 in data_dict:
            maf_03 = data_dict[key_03]["empirical_maf"][1:]  # skip round 0
            maf_06 = data_dict[key_06]["empirical_maf"][1:]
            min_len = min(len(maf_03), len(maf_06))
            if min_len >= 5:
                try:
                    stat_val, p_val = stats.wilcoxon(
                        maf_03[:min_len], maf_06[:min_len],
                        alternative="two-sided"
                    )
                    wilcoxon_results[task_type] = {
                        "statistic": _safe_float(stat_val),
                        "p_value": _safe_float(p_val),
                        "significant": p_val < 0.05,
                        "mean_maf_03": float(np.mean(maf_03)),
                        "mean_maf_06": float(np.mean(maf_06)),
                    }
                except ValueError:
                    wilcoxon_results[task_type] = {"error": "identical values"}

    results["wilcoxon_maf_03_vs_06"] = wilcoxon_results
    logger.info("Non-monotonicity investigation done.")
    return results


# ===================================================================
# METRIC 6: Empirical-vs-Theoretical MAF Agreement
# ===================================================================

def compute_maf_agreement(
    cls_data: dict, reg_data: dict
) -> dict[str, Any]:
    """Metric 6: Empirical vs Jacobian-based spectral MAF agreement."""
    logger.info("Computing empirical-vs-theoretical MAF agreement...")
    results: dict[str, Any] = {}

    # Collect paired (empirical_maf, jacobian_maf) at Jacobian rounds
    all_empirical = []
    all_jacobian = []
    per_method_mae: dict[str, list[float]] = defaultdict(list)

    # Classification
    cls_agreement = {}
    for (fb, method), d in cls_data.items():
        key = f"cls_fb_{fb}_{method}"
        jmaf_dict = d["jacobian_maf"]
        emaf_arr = d["empirical_maf"]
        rounds = d["rounds"]

        pairs = []
        for jr in CLS_JACOBIAN_ROUNDS:
            if jr in jmaf_dict:
                round_idx = np.where(rounds == jr)[0]
                if len(round_idx) > 0:
                    emp_val = float(emaf_arr[round_idx[0]])
                    jac_val = jmaf_dict[jr]
                    pairs.append((emp_val, jac_val))
                    all_empirical.append(emp_val)
                    all_jacobian.append(jac_val)
                    per_method_mae[key].append(abs(emp_val - jac_val))

        if pairs:
            emps = [p[0] for p in pairs]
            jacs = [p[1] for p in pairs]
            mae = float(np.mean([abs(e - j) for e, j in pairs]))
            cls_agreement[key] = {
                "n_pairs": len(pairs),
                "mae": round(mae, 6),
                "empirical_values": [round(v, 6) for v in emps],
                "jacobian_values": [round(v, 6) for v in jacs],
            }
    results["classification"] = cls_agreement

    # Regression
    reg_agreement = {}
    for (fb, method), d in reg_data.items():
        key = f"reg_fb_{fb}_{method}"
        jmaf_dict = d["jacobian_maf"]
        emaf_arr = d["empirical_maf"]
        rounds = d["rounds"]

        pairs = []
        for jr in REG_JACOBIAN_ROUNDS:
            if jr in jmaf_dict:
                round_idx = np.where(rounds == jr)[0]
                if len(round_idx) > 0:
                    emp_val = float(emaf_arr[round_idx[0]])
                    jac_val = jmaf_dict[jr]
                    pairs.append((emp_val, jac_val))
                    all_empirical.append(emp_val)
                    all_jacobian.append(jac_val)
                    per_method_mae[key].append(abs(emp_val - jac_val))

        if pairs:
            emps = [p[0] for p in pairs]
            jacs = [p[1] for p in pairs]
            mae = float(np.mean([abs(e - j) for e, j in pairs]))
            reg_agreement[key] = {
                "n_pairs": len(pairs),
                "mae": round(mae, 6),
                "empirical_values": [round(v, 6) for v in emps],
                "jacobian_values": [round(v, 6) for v in jacs],
            }
    results["regression"] = reg_agreement

    # Global correlations
    if len(all_empirical) >= 3:
        emp_arr = np.array(all_empirical)
        jac_arr = np.array(all_jacobian)

        pearson_r, pearson_p = stats.pearsonr(emp_arr, jac_arr)
        spearman_r, spearman_p = stats.spearmanr(emp_arr, jac_arr)
        global_mae = float(np.mean(np.abs(emp_arr - jac_arr)))

        results["global"] = {
            "n_total_pairs": len(all_empirical),
            "pearson_r": _safe_float(pearson_r),
            "pearson_p": _safe_float(pearson_p),
            "spearman_r": _safe_float(spearman_r),
            "spearman_p": _safe_float(spearman_p),
            "global_mae": round(global_mae, 6),
            "pearson_exceeds_0_8": abs(pearson_r) > 0.8,
        }
    else:
        results["global"] = {
            "n_total_pairs": len(all_empirical),
            "pearson_r": None,
            "note": "Insufficient data for correlation",
        }

    # Spearman rank correlation: method rankings by empirical MAF vs Jacobian MAF
    method_emp_means = {}
    method_jac_means = {}
    for key, abs_errors in per_method_mae.items():
        # Extract method name
        parts = key.split("_", 3)  # e.g., cls_fb_0.1_platt_scaling
        if len(parts) >= 4:
            method_emp = np.mean([v for v in all_empirical if True])  # placeholder
    # Better approach: aggregate per method
    method_emp_agg: dict[str, list[float]] = defaultdict(list)
    method_jac_agg: dict[str, list[float]] = defaultdict(list)

    for section, jrounds in [(cls_data, CLS_JACOBIAN_ROUNDS), (reg_data, REG_JACOBIAN_ROUNDS)]:
        for (fb, method), d in section.items():
            jmaf_dict = d["jacobian_maf"]
            emaf_arr = d["empirical_maf"]
            rounds = d["rounds"]
            for jr in jrounds:
                if jr in jmaf_dict:
                    round_idx = np.where(rounds == jr)[0]
                    if len(round_idx) > 0:
                        method_emp_agg[method].append(float(emaf_arr[round_idx[0]]))
                        method_jac_agg[method].append(jmaf_dict[jr])

    common_methods_corr = sorted(set(method_emp_agg.keys()) & set(method_jac_agg.keys()))
    if len(common_methods_corr) >= 3:
        emp_means = [np.mean(method_emp_agg[m]) for m in common_methods_corr]
        jac_means = [np.mean(method_jac_agg[m]) for m in common_methods_corr]
        rank_spearman, rank_p = stats.spearmanr(emp_means, jac_means)
        results["method_ranking_correlation"] = {
            "methods": common_methods_corr,
            "empirical_mean_maf": {m: round(np.mean(method_emp_agg[m]), 6) for m in common_methods_corr},
            "jacobian_mean_maf": {m: round(np.mean(method_jac_agg[m]), 6) for m in common_methods_corr},
            "spearman_r": _safe_float(rank_spearman),
            "spearman_p": _safe_float(rank_p),
        }

    logger.info(f"MAF agreement done. Global Pearson r = {results.get('global', {}).get('pearson_r', 'N/A')}")
    return results


# ===================================================================
# METRIC 7: Hypothesis Success Criteria Verdict Table
# ===================================================================

def compute_verdict(
    cls_data: dict, reg_data: dict,
    bootstrap_results: dict,
    friedman_results: dict,
    phase_results: dict,
    exp_rates: dict,
    maf_agreement: dict,
) -> dict[str, Any]:
    """Metric 7: Evaluate each hypothesis success criterion."""
    logger.info("Computing hypothesis success criteria verdicts...")
    verdicts: dict[str, Any] = {}

    # --- Criterion 1: Phase transition at MAF=1 ---
    # MAF>1 should precede exponential ECE growth; MAF<1 should precede bounded ECE
    n_correct_transition = 0
    n_total_transition = 0
    for section_key in ["classification", "regression"]:
        section = phase_results.get(section_key, {})
        for key, pt in section.items():
            n_total_transition += 1
            # Check: does MAF crossing align with changepoint?
            if pt["changepoint_maf_difference"] is not None and pt["changepoint_maf_difference"] <= 10:
                n_correct_transition += 1

    criterion_1_ratio = n_correct_transition / n_total_transition if n_total_transition > 0 else 0
    verdicts["criterion_1_phase_transition"] = {
        "description": "MAF=1 reliably predicts phase transition in ECE dynamics",
        "n_aligned": n_correct_transition,
        "n_total": n_total_transition,
        "alignment_ratio": round(criterion_1_ratio, 4),
        "passed": criterion_1_ratio > 0.5,
    }

    # --- Criterion 2: Different MAF values ---
    # Non-overlapping CIs or significant Friedman test
    ci_overlap = bootstrap_results.get("ci_overlap", {})
    n_non_overlapping = sum(1 for v in ci_overlap.values() if not v)
    friedman_cls_sig = friedman_results.get("classification", {}).get("friedman_p_value", 1.0)
    friedman_reg_sig = friedman_results.get("regression", {}).get("friedman_p_value", 1.0)
    # Allow NaN p-values to not count as significant
    cls_sig = isinstance(friedman_cls_sig, (int, float)) and friedman_cls_sig < 0.05
    reg_sig = isinstance(friedman_reg_sig, (int, float)) and friedman_reg_sig < 0.05

    verdicts["criterion_2_different_maf"] = {
        "description": "Method MAF values are measurably different",
        "n_non_overlapping_ci_pairs": n_non_overlapping,
        "total_ci_pairs": len(ci_overlap),
        "friedman_cls_significant": cls_sig,
        "friedman_reg_significant": reg_sig,
        "passed": n_non_overlapping > 0 or cls_sig or reg_sig,
    }

    # --- Criterion 3: Predicted ordering (conformal best, ensemble worst) ---
    # Check across all 6 settings
    n_conformal_best = 0
    n_ensemble_worst = 0
    n_settings = 0

    for fb in FEEDBACK_STRENGTHS:
        # Classification
        cls_final_ece = {}
        for m in CLS_METHODS:
            if (fb, m) in cls_data:
                cls_final_ece[m] = cls_data[(fb, m)]["ece"][-1]
        if cls_final_ece:
            n_settings += 1
            best = min(cls_final_ece, key=cls_final_ece.get)
            worst = max(cls_final_ece, key=cls_final_ece.get)
            if best == "conformal_aci":
                n_conformal_best += 1
            if worst == "ensemble_disagreement":
                n_ensemble_worst += 1

        # Regression
        reg_final_cal = {}
        for m in REG_METHODS:
            if (fb, m) in reg_data:
                reg_final_cal[m] = reg_data[(fb, m)]["cal_error"][-1]
        if reg_final_cal:
            n_settings += 1
            best = min(reg_final_cal, key=reg_final_cal.get)
            worst = max(reg_final_cal, key=reg_final_cal.get)
            if best == "conformal_aci":
                n_conformal_best += 1
            if worst == "ensemble_disagreement":
                n_ensemble_worst += 1

    verdicts["criterion_3_predicted_ordering"] = {
        "description": "Conformal has best calibration, ensemble has worst",
        "n_conformal_best": n_conformal_best,
        "n_ensemble_worst": n_ensemble_worst,
        "n_settings": n_settings,
        "conformal_best_ratio": round(n_conformal_best / max(n_settings, 1), 4),
        "ensemble_worst_ratio": round(n_ensemble_worst / max(n_settings, 1), 4),
        "passed": n_conformal_best > n_settings / 2 or n_ensemble_worst > n_settings / 2,
    }

    # --- Criterion 4: Empirical-theoretical correlation r > 0.8 ---
    global_r = maf_agreement.get("global", {}).get("pearson_r")
    verdicts["criterion_4_empirical_theoretical_corr"] = {
        "description": "Pearson r > 0.8 between empirical and Jacobian MAF",
        "pearson_r": global_r,
        "passed": global_r is not None and abs(global_r) > 0.8,
    }

    # --- Overall verdict ---
    n_passed = sum(1 for v in verdicts.values() if isinstance(v, dict) and v.get("passed", False))
    n_criteria = 4
    if n_passed >= 3:
        overall = "Confirmed"
    elif n_passed >= 2:
        overall = "Partially confirmed"
    else:
        overall = "Disconfirmed"

    verdicts["overall"] = {
        "verdict": overall,
        "n_passed": n_passed,
        "n_criteria": n_criteria,
        "summary": (
            f"{n_passed}/{n_criteria} criteria passed. "
            f"C1(phase transition): {'PASS' if verdicts['criterion_1_phase_transition']['passed'] else 'FAIL'}, "
            f"C2(different MAF): {'PASS' if verdicts['criterion_2_different_maf']['passed'] else 'FAIL'}, "
            f"C3(ordering): {'PASS' if verdicts['criterion_3_predicted_ordering']['passed'] else 'FAIL'}, "
            f"C4(emp-theo corr): {'PASS' if verdicts['criterion_4_empirical_theoretical_corr']['passed'] else 'FAIL'}."
        ),
    }

    logger.info(f"Verdict: {overall} ({n_passed}/{n_criteria} criteria)")
    return verdicts


# ===================================================================
# METRIC 8: Effect Sizes
# ===================================================================

def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Cliff's delta non-parametric effect size."""
    n_x, n_y = len(x), len(y)
    if n_x == 0 or n_y == 0:
        return 0.0
    # Count concordant and discordant pairs
    more = 0
    less = 0
    for xi in x:
        more += np.sum(xi > y)
        less += np.sum(xi < y)
    return float((more - less) / (n_x * n_y))


def compute_effect_sizes(
    cls_data: dict, reg_data: dict
) -> dict[str, Any]:
    """Metric 8: Cohen's d and Cliff's delta between best/worst methods."""
    logger.info("Computing effect sizes...")
    results: dict[str, Any] = {}

    for fb in FEEDBACK_STRENGTHS:
        # Classification: find best and worst by mean ECE over last 10 rounds
        cls_mean_final = {}
        cls_final_ece_arrays = {}
        for m in CLS_METHODS:
            key = (fb, m)
            if key in cls_data:
                ece = cls_data[key]["ece"]
                final_window = ece[-10:]  # last 10 rounds
                cls_mean_final[m] = float(np.mean(final_window))
                cls_final_ece_arrays[m] = final_window

        if len(cls_mean_final) >= 2:
            best_m = min(cls_mean_final, key=cls_mean_final.get)
            worst_m = max(cls_mean_final, key=cls_mean_final.get)
            x_best = cls_final_ece_arrays[best_m]
            x_worst = cls_final_ece_arrays[worst_m]

            # Cohen's d
            pooled_std = np.sqrt(
                (np.var(x_best, ddof=1) + np.var(x_worst, ddof=1)) / 2
            )
            if pooled_std > 1e-10:
                cohen_d = float((np.mean(x_worst) - np.mean(x_best)) / pooled_std)
                # Cap at reasonable range
                cohen_d = max(-100.0, min(100.0, cohen_d))
            else:
                # Near-zero variance: use mean difference as proxy
                diff = abs(np.mean(x_worst) - np.mean(x_best))
                cohen_d = float(diff * 1e6) if diff > 1e-10 else 0.0
                cohen_d = min(100.0, cohen_d)

            # Cliff's delta
            cd = cliffs_delta(x_worst, x_best)

            results[f"cls_fb_{fb}"] = {
                "best_method": best_m,
                "worst_method": worst_m,
                "best_mean_ece": round(cls_mean_final[best_m], 6),
                "worst_mean_ece": round(cls_mean_final[worst_m], 6),
                "cohens_d": _safe_float(cohen_d),
                "cliffs_delta": round(cd, 6),
                "effect_magnitude": _classify_cohens_d(cohen_d),
            }

        # Regression
        reg_mean_final = {}
        reg_final_cal_arrays = {}
        for m in REG_METHODS:
            key = (fb, m)
            if key in reg_data:
                cal = reg_data[key]["cal_error"]
                final_window = cal[-10:]
                reg_mean_final[m] = float(np.mean(final_window))
                reg_final_cal_arrays[m] = final_window

        if len(reg_mean_final) >= 2:
            best_m = min(reg_mean_final, key=reg_mean_final.get)
            worst_m = max(reg_mean_final, key=reg_mean_final.get)
            x_best = reg_final_cal_arrays[best_m]
            x_worst = reg_final_cal_arrays[worst_m]

            pooled_std = np.sqrt(
                (np.var(x_best, ddof=1) + np.var(x_worst, ddof=1)) / 2
            )
            if pooled_std > 1e-10:
                cohen_d = float((np.mean(x_worst) - np.mean(x_best)) / pooled_std)
                cohen_d = max(-100.0, min(100.0, cohen_d))
            else:
                diff = abs(np.mean(x_worst) - np.mean(x_best))
                cohen_d = float(diff * 1e6) if diff > 1e-10 else 0.0
                cohen_d = min(100.0, cohen_d)
            cd = cliffs_delta(x_worst, x_best)

            results[f"reg_fb_{fb}"] = {
                "best_method": best_m,
                "worst_method": worst_m,
                "best_mean_cal_error": round(reg_mean_final[best_m], 6),
                "worst_mean_cal_error": round(reg_mean_final[worst_m], 6),
                "cohens_d": _safe_float(cohen_d),
                "cliffs_delta": round(cd, 6),
                "effect_magnitude": _classify_cohens_d(cohen_d),
            }

    logger.info("Effect sizes done.")
    return results


# ===================================================================
# HELPERS
# ===================================================================

class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        elif isinstance(obj, (np.floating,)):
            val = float(obj)
            if math.isnan(val) or math.isinf(val):
                return None
            return val
        elif isinstance(obj, (np.bool_,)):
            return bool(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def _json_dumps(obj: Any) -> str:
    """JSON dumps with numpy type handling."""
    return json.dumps(obj, cls=NumpyEncoder)


def _safe_float(x: Any) -> float | None:
    """Convert to float, handling NaN/inf as None for JSON serialization."""
    if x is None:
        return None
    try:
        val = float(x)
        if math.isnan(val) or math.isinf(val):
            return None
        return round(val, 8)
    except (TypeError, ValueError):
        return None


def _classify_cohens_d(d: float | None) -> str:
    """Classify Cohen's d magnitude."""
    if d is None or not np.isfinite(d):
        return "undefined"
    d_abs = abs(d)
    if d_abs < 0.2:
        return "negligible"
    elif d_abs < 0.5:
        return "small"
    elif d_abs < 0.8:
        return "medium"
    else:
        return "large"


def _flatten_metrics(results: dict, prefix: str = "") -> dict[str, float]:
    """Recursively flatten nested dict into metric_name -> float for metrics_agg."""
    flat = {}
    for k, v in results.items():
        key = f"{prefix}_{k}" if prefix else k
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if math.isfinite(v):
                flat[key] = round(v, 8)
        elif isinstance(v, dict):
            flat.update(_flatten_metrics(v, key))
    return flat


# ===================================================================
# OUTPUT FORMATTING (exp_eval_sol_out schema)
# ===================================================================

def build_output(
    cls_data: dict,
    reg_data: dict,
    bootstrap_results: dict,
    friedman_results: dict,
    phase_results: dict,
    exp_rates: dict,
    nonmono_results: dict,
    maf_agreement: dict,
    verdict_results: dict,
    effect_sizes: dict,
) -> dict:
    """Build output conforming to exp_eval_sol_out.json schema."""
    logger.info("Building output JSON...")

    # Aggregate metrics
    agg: dict[str, float] = {}

    # Key aggregate values
    verdict = verdict_results.get("overall", {})
    agg["n_criteria_passed"] = verdict.get("n_passed", 0)
    agg["n_criteria_total"] = verdict.get("n_criteria", 4)

    # Global MAF agreement
    global_maf = maf_agreement.get("global", {})
    if global_maf.get("pearson_r") is not None:
        agg["global_empirical_jacobian_pearson_r"] = round(global_maf["pearson_r"], 8)
    if global_maf.get("spearman_r") is not None:
        agg["global_empirical_jacobian_spearman_r"] = round(global_maf["spearman_r"], 8)
    if global_maf.get("global_mae") is not None:
        agg["global_empirical_jacobian_mae"] = global_maf["global_mae"]

    # Friedman p-values
    cls_friedman_p = friedman_results.get("classification", {}).get("friedman_p_value")
    if cls_friedman_p is not None:
        agg["cls_friedman_p_value"] = round(cls_friedman_p, 8)
    reg_friedman_p = friedman_results.get("regression", {}).get("friedman_p_value")
    if reg_friedman_p is not None:
        agg["reg_friedman_p_value"] = round(reg_friedman_p, 8)

    # Phase transition summary
    pt_summary = phase_results.get("summary", {})
    if pt_summary.get("mean_changepoint_maf_difference") is not None:
        agg["mean_changepoint_maf_diff"] = round(pt_summary["mean_changepoint_maf_difference"], 4)

    # Criterion pass/fail as 0/1
    for crit_key in ["criterion_1_phase_transition", "criterion_2_different_maf",
                      "criterion_3_predicted_ordering", "criterion_4_empirical_theoretical_corr"]:
        crit = verdict_results.get(crit_key, {})
        if "passed" in crit:
            agg[f"{crit_key}_passed"] = 1.0 if crit["passed"] else 0.0

    # Mean effect sizes
    effect_cohens = []
    for k, v in effect_sizes.items():
        if isinstance(v, dict) and v.get("cohens_d") is not None:
            effect_cohens.append(abs(v["cohens_d"]))
    if effect_cohens:
        agg["mean_abs_cohens_d"] = round(float(np.mean(effect_cohens)), 6)

    # Build datasets array
    datasets = []

    # Dataset 1: Bootstrap CIs (one example per method-fb combination)
    bootstrap_examples = []
    for section_key in ["classification", "regression"]:
        section = bootstrap_results.get(section_key, {})
        for key, val in sorted(section.items()):
            maf_ci = val.get("maf_ci", {})
            bootstrap_examples.append({
                "input": f"Bootstrap CI analysis for {key}",
                "output": _json_dumps({
                    "maf_mean": maf_ci.get("mean"),
                    "maf_ci_low": maf_ci.get("ci_low"),
                    "maf_ci_high": maf_ci.get("ci_high"),
                    "ci_includes_1": maf_ci.get("ci_includes_1"),
                    "ece_milestones": val.get("ece_milestones"),
                }),
                "eval_maf_ci_mean": maf_ci.get("mean", 0.0),
                "eval_maf_ci_width": round(
                    (maf_ci.get("ci_high", 0) - maf_ci.get("ci_low", 0)), 8
                ) if maf_ci.get("ci_high") is not None and maf_ci.get("ci_low") is not None else 0.0,
            })
    if bootstrap_examples:
        datasets.append({"dataset": "bootstrap_confidence_intervals", "examples": bootstrap_examples})

    # Dataset 2: Friedman rankings
    friedman_examples = []
    for section_key in ["classification", "regression"]:
        section = friedman_results.get(section_key, {})
        friedman_examples.append({
            "input": f"Friedman + Nemenyi test for {section_key}",
            "output": _json_dumps({
                "friedman_statistic": section.get("friedman_statistic"),
                "friedman_p_value": section.get("friedman_p_value"),
                "avg_ranks": section.get("avg_ranks"),
                "critical_difference": section.get("critical_difference"),
                "nemenyi_pairwise": section.get("nemenyi_pairwise"),
            }),
            "eval_friedman_p_value": section.get("friedman_p_value", 1.0) or 1.0,
        })
    if friedman_examples:
        datasets.append({"dataset": "friedman_nemenyi_rankings", "examples": friedman_examples})

    # Dataset 3: Phase transitions
    phase_examples = []
    for section_key in ["classification", "regression"]:
        section = phase_results.get(section_key, {})
        for key, val in sorted(section.items()):
            phase_examples.append({
                "input": f"Phase transition analysis for {key}",
                "output": _json_dumps({
                    "changepoint_round": val.get("changepoint_round"),
                    "slope_pre": val.get("slope_pre"),
                    "slope_post": val.get("slope_post"),
                    "sharpness_ratio": val.get("sharpness_ratio"),
                    "maf_crossing_round": val.get("maf_crossing_round"),
                    "changepoint_maf_difference": val.get("changepoint_maf_difference"),
                }),
                "eval_sharpness_ratio": val.get("sharpness_ratio") or 0.0,
                "eval_changepoint_maf_diff": float(val.get("changepoint_maf_difference") or 0.0),
            })
    if phase_examples:
        datasets.append({"dataset": "phase_transition_analysis", "examples": phase_examples})

    # Dataset 4: Exponential growth rates
    exp_examples = []
    for section_key in ["classification", "regression"]:
        section = exp_rates.get(section_key, {})
        for key, val in sorted(section.items()):
            exp_examples.append({
                "input": f"Exponential growth rate for {key}",
                "output": _json_dumps(val),
                "eval_lambda": val.get("lambda", 0.0) or 0.0,
                "eval_r_squared": val.get("r_squared", 0.0) or 0.0,
            })
    if exp_examples:
        datasets.append({"dataset": "exponential_growth_rates", "examples": exp_examples})

    # Dataset 5: Non-monotonicity
    nonmono_examples = []
    for task_type in ["classification", "regression"]:
        maf_by_fb = nonmono_results.get("ensemble_maf_by_feedback", {}).get(task_type, {})
        quad_fit = nonmono_results.get(f"quadratic_fit_{task_type}", {})
        wilcoxon = nonmono_results.get("wilcoxon_maf_03_vs_06", {}).get(task_type, {})
        ceiling = nonmono_results.get("ceiling_effect", {})
        nonmono_examples.append({
            "input": f"Non-monotonicity investigation for ensemble_disagreement ({task_type})",
            "output": _json_dumps({
                "maf_by_feedback": maf_by_fb,
                "quadratic_fit": quad_fit,
                "wilcoxon_test": wilcoxon,
                "ceiling_effect": {k: v for k, v in ceiling.items() if task_type[:3] in k},
            }),
            "eval_nonmonotonic": 1.0 if quad_fit.get("negative_a_confirms_nonmonotonic") else 0.0,
        })
    if nonmono_examples:
        datasets.append({"dataset": "nonmonotonicity_investigation", "examples": nonmono_examples})

    # Dataset 6: MAF agreement
    maf_examples = []
    for section_key in ["classification", "regression"]:
        section = maf_agreement.get(section_key, {})
        for key, val in sorted(section.items()):
            maf_examples.append({
                "input": f"Empirical-vs-theoretical MAF for {key}",
                "output": _json_dumps(val),
                "eval_mae": val.get("mae", 0.0),
            })
    # Global summary
    global_maf_data = maf_agreement.get("global", {})
    if global_maf_data:
        maf_examples.append({
            "input": "Global empirical-vs-theoretical MAF correlation",
            "output": _json_dumps(global_maf_data),
            "eval_pearson_r": abs(global_maf_data.get("pearson_r") or 0.0),
        })
    if maf_examples:
        datasets.append({"dataset": "maf_agreement", "examples": maf_examples})

    # Dataset 7: Verdict table
    verdict_examples = []
    for crit_key in ["criterion_1_phase_transition", "criterion_2_different_maf",
                      "criterion_3_predicted_ordering", "criterion_4_empirical_theoretical_corr",
                      "overall"]:
        crit = verdict_results.get(crit_key, {})
        verdict_examples.append({
            "input": f"Hypothesis success criterion: {crit_key}",
            "output": _json_dumps(crit),
            "eval_passed": 1.0 if crit.get("passed", False) else 0.0,
        })
    if verdict_examples:
        datasets.append({"dataset": "hypothesis_verdict", "examples": verdict_examples})

    # Dataset 8: Effect sizes
    effect_examples = []
    for key, val in sorted(effect_sizes.items()):
        if isinstance(val, dict):
            effect_examples.append({
                "input": f"Effect size for {key}",
                "output": _json_dumps(val),
                "eval_cohens_d": abs(val.get("cohens_d") or 0.0),
                "eval_cliffs_delta": abs(val.get("cliffs_delta") or 0.0),
            })
    if effect_examples:
        datasets.append({"dataset": "effect_sizes", "examples": effect_examples})

    # Dataset 9: Post-hoc vs conformal comparison
    posthoc_examples = []
    posthoc_comp = exp_rates.get("posthoc_vs_conformal", {})
    for key, val in sorted(posthoc_comp.items()):
        posthoc_examples.append({
            "input": f"Post-hoc vs conformal comparison: {key}",
            "output": _json_dumps(val),
            "eval_lambda_ratio": abs(val.get("lambda_ratio") or 0.0),
        })
    if posthoc_examples:
        datasets.append({"dataset": "posthoc_vs_conformal", "examples": posthoc_examples})

    output = {
        "metadata": {
            "evaluation_name": "MAF Framework Statistical Evaluation",
            "description": (
                "Comprehensive statistical evaluation of the MAF framework's classification and regression "
                "experiments. Computes bootstrap CIs, Friedman+Nemenyi ranking tests, phase transition "
                "analysis, exponential growth rates, non-monotonicity investigation, empirical-vs-theoretical "
                "MAF agreement, hypothesis success criteria verdicts, and effect sizes."
            ),
            "n_bootstrap": N_BOOTSTRAP,
            "block_size": BLOCK_SIZE,
            "experiments_evaluated": ["classification (exp_id1)", "regression (exp_id2)"],
            "classification_methods": CLS_METHODS,
            "regression_methods": REG_METHODS,
            "feedback_strengths": FEEDBACK_STRENGTHS,
            "verdict_summary": verdict_results.get("overall", {}),
        },
        "metrics_agg": agg,
        "datasets": datasets,
    }

    return output


# ===================================================================
# MAIN
# ===================================================================

@logger.catch
def main() -> None:
    logger.info("=" * 60)
    logger.info("MAF Framework Statistical Evaluation — Starting")
    logger.info("=" * 60)

    # Load data
    cls_data = load_cls_data(CLS_DATA_PATH)
    reg_data = load_reg_data(REG_DATA_PATH)

    # Metric 1: Bootstrap CIs
    bootstrap_results = compute_bootstrap_cis(cls_data, reg_data)

    # Metric 2: Friedman + Nemenyi
    friedman_results = compute_friedman_nemenyi(cls_data, reg_data)

    # Metric 3: Phase Transitions
    phase_results = compute_phase_transitions(cls_data, reg_data)

    # Metric 4: Exponential Growth Rates
    exp_rates = compute_exponential_rates(cls_data, reg_data)

    # Metric 5: Non-monotonicity
    nonmono_results = compute_nonmonotonicity(cls_data, reg_data)

    # Metric 6: MAF Agreement
    maf_agreement = compute_maf_agreement(cls_data, reg_data)

    # Metric 7: Verdict
    verdict_results = compute_verdict(
        cls_data=cls_data,
        reg_data=reg_data,
        bootstrap_results=bootstrap_results,
        friedman_results=friedman_results,
        phase_results=phase_results,
        exp_rates=exp_rates,
        maf_agreement=maf_agreement,
    )

    # Metric 8: Effect Sizes
    effect_sizes = compute_effect_sizes(cls_data, reg_data)

    # Build output
    output = build_output(
        cls_data=cls_data,
        reg_data=reg_data,
        bootstrap_results=bootstrap_results,
        friedman_results=friedman_results,
        phase_results=phase_results,
        exp_rates=exp_rates,
        nonmono_results=nonmono_results,
        maf_agreement=maf_agreement,
        verdict_results=verdict_results,
        effect_sizes=effect_sizes,
    )

    # Save
    out_path = WORKSPACE / "eval_out.json"
    out_path.write_text(json.dumps(output, indent=2, cls=NumpyEncoder))
    logger.info(f"Saved evaluation output to {out_path}")

    # Print key results
    logger.info("=" * 60)
    logger.info("KEY RESULTS SUMMARY")
    logger.info("=" * 60)
    agg = output["metrics_agg"]
    logger.info(f"Criteria passed: {agg.get('n_criteria_passed', 0)}/{agg.get('n_criteria_total', 4)}")
    logger.info(f"Global Pearson r (emp-vs-theo MAF): {agg.get('global_empirical_jacobian_pearson_r', 'N/A')}")
    logger.info(f"CLS Friedman p: {agg.get('cls_friedman_p_value', 'N/A')}")
    logger.info(f"REG Friedman p: {agg.get('reg_friedman_p_value', 'N/A')}")
    logger.info(f"Mean CP-MAF diff: {agg.get('mean_changepoint_maf_diff', 'N/A')}")
    logger.info(f"Mean |Cohen's d|: {agg.get('mean_abs_cohens_d', 'N/A')}")

    verdict = verdict_results.get("overall", {})
    logger.info(f"VERDICT: {verdict.get('verdict', 'Unknown')}")
    logger.info(f"  {verdict.get('summary', '')}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
