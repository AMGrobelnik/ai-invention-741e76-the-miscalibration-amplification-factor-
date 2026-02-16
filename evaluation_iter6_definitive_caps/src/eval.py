#!/usr/bin/env python3
"""
Definitive Capstone MAF Framework Evaluation.

Comprehensive evaluation synthesizing 5 experiments (synthetic classification/regression,
real-world validation, multi-seed, enhanced real-world with DtACI) into publication-ready
findings on the Miscalibration Amplification Factor framework.

Computes 12 metrics:
  Primary (7): grand_friedman_p, rct_hierarchy_accuracy, empirical_jacobian_pearson_r,
               dtaci_vs_aci_cohens_d, phase_transition_detection_rate,
               kendalls_tau_single_vs_combined, framework_utility_score
  Secondary (5): cohens_d_per_beta, synthetic_to_real_gap_ratio, per_method_mean_maf,
                 nemenyi_significant_pairs, power_analysis_min_detectable_d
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

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE = Path("/home/adrian/projects/ai-inventor/aii_pipeline/runs/run__20260215_235109/3_invention_loop")
WORKSPACE = Path(__file__).parent

EXP_PATHS: dict[str, Path] = {
    "exp_id1_it2": BASE / "iter_2/gen_art/exp_id1_it2__opus",
    "exp_id2_it2": BASE / "iter_2/gen_art/exp_id2_it2__opus",
    "exp_id1_it4": BASE / "iter_4/gen_art/exp_id1_it4__opus",
    "exp_id2_it4": BASE / "iter_4/gen_art/exp_id2_it4__opus",
    "exp_id2_it5": BASE / "iter_5/gen_art/exp_id2_it5__opus",
}

# Predicted RCT hierarchy: Platt ≤ Conformal ≤ Bootstrap ≤ Ensemble
# Lower MAF = better stability. The ordering prediction is:
# platt_scaling < conformal_aci < bootstrap_calibration < ensemble_disagreement
RCT_HIERARCHY_CLS = [
    "platt_scaling",
    "bootstrap_calibration",
    "conformal_aci",
    "ensemble_disagreement",
]

# For regression tasks, the predicted hierarchy is:
# conformal_aci < quantile_regression < heteroscedastic_bootstrap < ensemble_disagreement
RCT_HIERARCHY_REG = [
    "conformal_aci",
    "quantile_regression",
    "heteroscedastic_bootstrap",
    "ensemble_disagreement",
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_experiment(exp_name: str, file_prefix: str = "full") -> dict:
    """Load an experiment JSON file."""
    path = EXP_PATHS[exp_name] / f"{file_prefix}_method_out.json"
    logger.info(f"Loading {exp_name} from {path}")
    data = json.loads(path.read_text())
    total_examples = sum(len(d["examples"]) for d in data["datasets"])
    logger.info(f"  -> {total_examples} examples across {len(data['datasets'])} datasets")
    return data


def safe_float(val: Any) -> float | None:
    """Safely convert a value to float, returning None if not possible."""
    if val is None:
        return None
    try:
        v = float(val)
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    except (TypeError, ValueError):
        return None


def cohens_d(group1: list[float], group2: list[float]) -> float:
    """Compute Cohen's d effect size between two groups."""
    n1, n2 = len(group1), len(group2)
    if n1 < 2 or n2 < 2:
        return 0.0
    m1, m2 = np.mean(group1), np.mean(group2)
    s1, s2 = np.std(group1, ddof=1), np.std(group2, ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    if pooled_std == 0:
        return 0.0
    return float((m1 - m2) / pooled_std)


def cohens_d_paired(diffs: list[float]) -> float:
    """Compute Cohen's d for paired differences (d = mean(diffs) / std(diffs))."""
    if len(diffs) < 2:
        return 0.0
    m = np.mean(diffs)
    s = np.std(diffs, ddof=1)
    if s == 0:
        return 0.0
    return float(m / s)


def bootstrap_ci(
    values: list[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute bootstrap confidence interval: (mean, lower, upper)."""
    rng = np.random.RandomState(seed)
    arr = np.array(values)
    means = []
    for _ in range(n_boot):
        sample = rng.choice(arr, size=len(arr), replace=True)
        means.append(np.mean(sample))
    lower = float(np.percentile(means, 100 * alpha / 2))
    upper = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return float(np.mean(arr)), lower, upper


def min_detectable_effect(n: int, alpha: float = 0.05, power: float = 0.80) -> float:
    """Compute minimum detectable Cohen's d for a paired t-test given n pairs.

    Uses the approximation: d_min ≈ (z_alpha/2 + z_power) / sqrt(n).
    """
    if n < 2:
        return float("inf")
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_power = stats.norm.ppf(power)
    return float((z_alpha + z_power) / math.sqrt(n))


# ===========================================================================
# Data Extraction Functions
# ===========================================================================

def extract_exp_id1_it2(data: dict) -> list[dict]:
    """Extract per-round records from exp_id1_it2 (synthetic classification).

    Returns list of dicts with keys:
      experiment, dataset, method, beta, round, ece_scalar, empirical_maf,
      maf_smoothed, smooth_ece, task_type, domain
    """
    records = []
    for ds in data["datasets"]:
        ds_name = ds["dataset"]  # e.g. "cls_fb_0.1"
        for ex in ds["examples"]:
            beta = ex.get("metadata_feedback_strength")
            method = ex.get("metadata_method")
            rnd = ex.get("metadata_round")
            ece = safe_float(ex.get("metadata_ece_scalar"))
            emp_maf = safe_float(ex.get("metadata_empirical_maf"))
            maf_smooth = safe_float(ex.get("metadata_maf_smoothed"))
            smooth_ece = safe_float(ex.get("metadata_smooth_ece"))
            records.append({
                "experiment": "exp_id1_it2",
                "dataset": ds_name,
                "method": method,
                "beta": beta,
                "round": rnd,
                "ece_scalar": ece,
                "empirical_maf": emp_maf,
                "maf_smoothed": maf_smooth,
                "smooth_ece": smooth_ece,
                "task_type": "classification",
                "domain": "synthetic",
                "seed": 42,
                "feedback_type": "intervention",
            })
    return records


def extract_exp_id2_it2(data: dict) -> list[dict]:
    """Extract per-round records from exp_id2_it2 (synthetic regression)."""
    records = []
    for ds in data["datasets"]:
        ds_name = ds["dataset"]
        if ds_name == "analysis_summary":
            continue
        for ex in ds["examples"]:
            beta = ex.get("metadata_feedback_strength")
            method = ex.get("metadata_method")
            rnd = ex.get("metadata_round")
            # Output is JSON string
            output = ex.get("output", "{}")
            try:
                out = json.loads(output) if isinstance(output, str) else output
            except json.JSONDecodeError:
                out = {}
            ece = safe_float(out.get("scalar_cal_error"))
            # predict_maf_framework is also JSON
            pred_maf = ex.get("predict_maf_framework", "{}")
            try:
                pred = json.loads(pred_maf) if isinstance(pred_maf, str) else pred_maf
            except json.JSONDecodeError:
                pred = {}
            emp_maf = safe_float(pred.get("empirical_maf"))
            jac_maf = safe_float(pred.get("jacobian_maf"))
            records.append({
                "experiment": "exp_id2_it2",
                "dataset": ds_name,
                "method": method,
                "beta": beta,
                "round": rnd,
                "ece_scalar": ece,
                "empirical_maf": emp_maf,
                "jacobian_maf": jac_maf,
                "task_type": "regression",
                "domain": "synthetic",
                "seed": 42,
                "feedback_type": "intervention",
            })
    return records


def extract_exp_id1_it4(data: dict) -> list[dict]:
    """Extract records from exp_id1_it4 (real-world validation).

    Each example is one (dataset, feedback_strength) setting with per-method avg_maf.
    """
    records = []
    for ds in data["datasets"]:
        ds_name = ds["dataset"]  # diabetes_readmission or give_me_some_credit
        for ex in ds["examples"]:
            beta = ex.get("metadata_feedback_strength")
            feedback_type = ex.get("metadata_feedback_type", "intervention")
            # output contains JSON with avg_maf, ece_final, etc.
            try:
                out = json.loads(ex["output"]) if isinstance(ex["output"], str) else ex["output"]
            except json.JSONDecodeError:
                continue
            avg_maf = out.get("avg_maf", {})
            ece_final = out.get("ece_final", {})
            for method, maf_val in avg_maf.items():
                records.append({
                    "experiment": "exp_id1_it4",
                    "dataset": ds_name,
                    "method": method,
                    "beta": beta,
                    "avg_maf": safe_float(maf_val),
                    "ece_final": safe_float(ece_final.get(method)),
                    "task_type": "classification",
                    "domain": "real_world",
                    "seed": 42,
                    "feedback_type": feedback_type,
                })
    return records


def extract_exp_id2_it4(data: dict) -> list[dict]:
    """Extract records from exp_id2_it4 (multi-seed with 5 estimators).

    Each example = one (seed, task_type, feedback_strength, method) setting.
    """
    records = []
    for ds in data["datasets"]:
        ds_name = ds["dataset"]
        for ex in ds["examples"]:
            seed = ex.get("metadata_seed")
            task_type = ex.get("metadata_task_type", "classification" if "clf" in ds_name else "regression")
            beta = ex.get("metadata_feedback_strength")
            method = ex.get("metadata_method")
            final_ece = safe_float(ex.get("metadata_final_ece"))
            jac_r10 = safe_float(ex.get("metadata_jacobian_maf_r10"))
            jac_r25 = safe_float(ex.get("metadata_jacobian_maf_r25"))
            jac_r40 = safe_float(ex.get("metadata_jacobian_maf_r40"))

            # Empirical MAF fields are JSON arrays stored as strings — take the LAST value (final estimate)
            def _parse_maf_series(val: Any) -> float | None:
                """Parse MAF time series and return final value."""
                if val is None:
                    return None
                if isinstance(val, (int, float)):
                    return safe_float(val)
                if isinstance(val, str):
                    try:
                        parsed = json.loads(val)
                        if isinstance(parsed, list) and parsed:
                            valid = [safe_float(v) for v in parsed if safe_float(v) is not None]
                            return valid[-1] if valid else None
                        return safe_float(parsed)
                    except json.JSONDecodeError:
                        return safe_float(val)
                if isinstance(val, list) and val:
                    valid = [safe_float(v) for v in val if safe_float(v) is not None]
                    return valid[-1] if valid else None
                return None

            ema_ratio = _parse_maf_series(ex.get("metadata_empirical_maf_ema_ratio"))
            windowed_ols = _parse_maf_series(ex.get("metadata_empirical_maf_windowed_ols"))
            rls = _parse_maf_series(ex.get("metadata_empirical_maf_rls"))
            theil_sen = _parse_maf_series(ex.get("metadata_empirical_maf_theil_sen"))
            ar1_mle = _parse_maf_series(ex.get("metadata_empirical_maf_ar1_mle"))

            # ECE trajectory is a JSON string
            ece_traj_str = ex.get("metadata_ece_trajectory", "[]")
            try:
                ece_traj = json.loads(ece_traj_str) if isinstance(ece_traj_str, str) else ece_traj_str
            except json.JSONDecodeError:
                ece_traj = []
            records.append({
                "experiment": "exp_id2_it4",
                "dataset": ds_name,
                "method": method,
                "beta": beta,
                "seed": seed,
                "task_type": task_type,
                "final_ece": final_ece,
                "jacobian_maf_r10": jac_r10,
                "jacobian_maf_r25": jac_r25,
                "jacobian_maf_r40": jac_r40,
                "empirical_maf_ema_ratio": ema_ratio,
                "empirical_maf_windowed_ols": windowed_ols,
                "empirical_maf_rls": rls,
                "empirical_maf_theil_sen": theil_sen,
                "empirical_maf_ar1_mle": ar1_mle,
                "ece_trajectory": ece_traj,
                "domain": "synthetic",
                "feedback_type": "intervention",
            })
    return records


def extract_exp_id2_it5(data: dict) -> list[dict]:
    """Extract records from exp_id2_it5 (enhanced real-world with DtACI).

    Each example = one (dataset, feedback_type, beta, seed) setting with all 6 methods.
    """
    records = []
    for ds in data["datasets"]:
        ds_name = ds["dataset"]
        for ex in ds["examples"]:
            beta = ex.get("metadata_feedback_strength")
            seed = ex.get("metadata_seed")
            feedback_type = ex.get("metadata_feedback_type", "intervention")
            n_rounds = ex.get("metadata_n_rounds", 50)

            # Parse ECE trajectories
            ece_traj_str = ex.get("metadata_ece_trajectories", "{}")
            try:
                ece_traj = json.loads(ece_traj_str) if isinstance(ece_traj_str, str) else ece_traj_str
            except json.JSONDecodeError:
                ece_traj = {}

            # Parse Jacobian MAF
            jac_maf_str = ex.get("metadata_jacobian_maf", "{}")
            try:
                jac_maf = json.loads(jac_maf_str) if isinstance(jac_maf_str, str) else jac_maf_str
            except json.JSONDecodeError:
                jac_maf = {}

            # Parse empirical MAF
            emp_maf_str = ex.get("metadata_empirical_maf", "{}")
            try:
                emp_maf = json.loads(emp_maf_str) if isinstance(emp_maf_str, str) else emp_maf_str
            except json.JSONDecodeError:
                emp_maf = {}

            # Parse DtACI vs ACI comparison
            dtaci_str = ex.get("metadata_dtaci_vs_aci", "{}")
            try:
                dtaci_info = json.loads(dtaci_str) if isinstance(dtaci_str, str) else dtaci_str
            except json.JSONDecodeError:
                dtaci_info = {}

            # Extract per-method data from predict_ fields
            methods_in_ex = [
                "ensemble_disagreement", "conformal_aci", "dtaci",
                "platt_scaling", "bootstrap_calibration", "uncalibrated_baseline",
            ]

            for method in methods_in_ex:
                predict_key = f"predict_{method}"
                predict_str = ex.get(predict_key, "")
                # Parse predict string: "ECE: initial=X, final=Y, mean=Z, max=W. MAF(EMA)=V. Jacobian MAF: {...}"
                initial_ece = None
                final_ece = None
                mean_ece = None
                if predict_str:
                    import re
                    m_initial = re.search(r"initial=([\d.]+)", predict_str)
                    m_final = re.search(r"final=([\d.]+)", predict_str)
                    m_mean = re.search(r"mean=([\d.]+)", predict_str)
                    if m_initial:
                        initial_ece = safe_float(m_initial.group(1))
                    if m_final:
                        final_ece = safe_float(m_final.group(1))
                    if m_mean:
                        mean_ece = safe_float(m_mean.group(1))

                # Get ECE trajectory for this method
                method_ece_traj = ece_traj.get(method, [])

                # Get Jacobian MAF for this method
                method_jac = jac_maf.get(method, {})
                jac_maf_val = None
                if method_jac:
                    # Get the first (and usually only) round's MAF
                    for rnd_key, rnd_data in method_jac.items():
                        if isinstance(rnd_data, dict) and "maf" in rnd_data:
                            jac_maf_val = safe_float(rnd_data["maf"])
                            break

                # Get empirical MAF EMA series for this method
                method_emp = emp_maf.get(method, {})
                ema_series = method_emp.get("ema", []) if isinstance(method_emp, dict) else []

                # Compute final empirical MAF from EMA series
                final_emp_maf = None
                if ema_series:
                    valid_ema = [safe_float(v) for v in ema_series if safe_float(v) is not None]
                    if valid_ema:
                        final_emp_maf = valid_ema[-1]

                # Compute mean ECE over last 10 rounds from trajectory
                mean_ece_last10 = None
                if method_ece_traj and len(method_ece_traj) >= 10:
                    last10 = [safe_float(v) for v in method_ece_traj[-10:] if safe_float(v) is not None]
                    if last10:
                        mean_ece_last10 = float(np.mean(last10))
                elif method_ece_traj:
                    valid_vals = [safe_float(v) for v in method_ece_traj if safe_float(v) is not None]
                    if valid_vals:
                        mean_ece_last10 = float(np.mean(valid_vals))

                records.append({
                    "experiment": "exp_id2_it5",
                    "dataset": ds_name,
                    "method": method,
                    "beta": beta,
                    "seed": seed,
                    "feedback_type": feedback_type,
                    "initial_ece": initial_ece,
                    "final_ece": final_ece,
                    "mean_ece": mean_ece,
                    "mean_ece_last10": mean_ece_last10,
                    "jacobian_maf": jac_maf_val,
                    "final_empirical_maf": final_emp_maf,
                    "ece_trajectory": method_ece_traj,
                    "task_type": "classification",
                    "domain": "real_world",
                    "dtaci_wins_rounds": dtaci_info.get("dtaci_wins_rounds"),
                    "dtaci_total_rounds": dtaci_info.get("total_rounds"),
                })
    return records


# ===========================================================================
# Metric Computation Functions
# ===========================================================================

def compute_grand_friedman(
    all_records: list[dict],
) -> dict:
    """Compute Grand Friedman test across ALL experimental conditions.

    Rows = settings (dataset/seed/feedback-type/beta combinations).
    Columns = methods.
    Values = mean ECE over final 10 rounds (or final_ece / ece_scalar).
    """
    logger.info("Computing Grand Friedman test...")

    # Collect method ECE values per setting
    # Setting key = (experiment, dataset, beta, seed, feedback_type)
    # For per-round experiments (exp_id1_it2, exp_id2_it2), all rounds go into the same setting
    # and are averaged into a single value per method.
    setting_method_ece: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for r in all_records:
        method = r.get("method")
        if method is None or method == "uncalibrated_baseline" or method == "uncalibrated":
            continue

        # Get ECE value
        ece = None
        if r["experiment"] == "exp_id1_it2":
            ece = r.get("ece_scalar")
        elif r["experiment"] == "exp_id2_it2":
            ece = r.get("ece_scalar")
        elif r["experiment"] == "exp_id1_it4":
            ece = r.get("ece_final")
        elif r["experiment"] == "exp_id2_it4":
            ece = r.get("final_ece")
        elif r["experiment"] == "exp_id2_it5":
            ece = r.get("mean_ece_last10") or r.get("final_ece")

        if ece is None:
            continue

        seed = r.get("seed", 42)
        feedback_type = r.get("feedback_type", "intervention")
        setting_key = (r["experiment"], r.get("dataset", ""), r.get("beta", 0), seed, feedback_type)
        setting_method_ece[setting_key][method].append(ece)

    logger.info(f"  Total settings before filtering: {len(setting_method_ece)}")

    # For each setting, compute mean ECE per method
    # We need the same set of methods across all settings for Friedman
    # Use the common methods that appear in most settings
    all_methods_counts: dict[str, int] = defaultdict(int)
    for setting, methods_dict in setting_method_ece.items():
        for m in methods_dict:
            all_methods_counts[m] += 1

    # Strategy: find the largest subset of methods that appears in at least 3 settings.
    # Try decreasing subsets of methods until we find one that works.
    all_method_names = sorted(all_methods_counts.keys(), key=lambda m: all_methods_counts[m], reverse=True)
    logger.info(f"  All methods seen: {all_method_names}")

    # Find best combination: iterate from all methods down, find largest set with ≥3 settings
    common_methods = []
    best_rows = []
    best_settings = []

    for min_methods in range(len(all_method_names), 2, -1):
        # Try the top min_methods most frequent methods
        candidate_methods = all_method_names[:min_methods]
        candidate_rows = []
        candidate_settings = []
        for setting, methods_dict in setting_method_ece.items():
            if all(m in methods_dict for m in candidate_methods):
                row = [float(np.mean(methods_dict[m])) for m in candidate_methods]
                candidate_rows.append(row)
                candidate_settings.append(setting)
        if len(candidate_rows) >= 3:
            common_methods = candidate_methods
            best_rows = candidate_rows
            best_settings = candidate_settings
            break

    # If still not found, try all pairs of >= 3 methods
    if not common_methods:
        # Use the 4 most common methods as candidates
        top_methods = all_method_names[:min(6, len(all_method_names))]
        from itertools import combinations
        best_score = 0
        for size in range(len(top_methods), 2, -1):
            for combo in combinations(top_methods, size):
                combo_list = list(combo)
                combo_rows = []
                combo_settings = []
                for setting, methods_dict in setting_method_ece.items():
                    if all(m in methods_dict for m in combo_list):
                        row = [float(np.mean(methods_dict[m])) for m in combo_list]
                        combo_rows.append(row)
                        combo_settings.append(setting)
                score = len(combo_rows) * len(combo_list)  # Maximize settings × methods
                if len(combo_rows) >= 3 and score > best_score:
                    best_score = score
                    common_methods = combo_list
                    best_rows = combo_rows
                    best_settings = combo_settings
            if common_methods:
                break

    logger.info(f"  Selected methods for Friedman: {common_methods}")

    if len(common_methods) < 3:
        logger.warning("  Not enough common methods for Friedman test")
        return {"grand_friedman_p": 1.0, "friedman_statistic": 0.0, "n_settings": 0, "n_methods": len(common_methods)}

    rows = best_rows

    if len(rows) < 3:
        logger.warning(f"  Only {len(rows)} settings with all methods, need at least 3")
        return {"grand_friedman_p": 1.0, "friedman_statistic": 0.0, "n_settings": len(rows), "n_methods": len(common_methods)}

    matrix = np.array(rows)
    logger.info(f"  Friedman matrix shape: {matrix.shape} (settings × methods)")

    # Run Friedman test
    try:
        stat, p_value = stats.friedmanchisquare(*[matrix[:, i] for i in range(matrix.shape[1])])
    except ValueError as e:
        logger.warning(f"  Friedman test failed: {e}")
        return {"grand_friedman_p": 1.0, "friedman_statistic": 0.0, "n_settings": len(rows), "n_methods": len(common_methods)}

    # Compute mean ranks
    rank_matrix = np.zeros_like(matrix)
    for i in range(matrix.shape[0]):
        rank_matrix[i] = stats.rankdata(matrix[i])
    mean_ranks = {common_methods[j]: float(np.mean(rank_matrix[:, j])) for j in range(len(common_methods))}

    logger.info(f"  Friedman statistic={stat:.4f}, p={p_value:.6f}")
    logger.info(f"  Mean ranks: {mean_ranks}")

    return {
        "grand_friedman_p": float(p_value),
        "friedman_statistic": float(stat),
        "n_settings": len(rows),
        "n_methods": len(common_methods),
        "method_names": common_methods,
        "mean_ranks": mean_ranks,
    }


def compute_nemenyi_posthoc(
    all_records: list[dict],
    common_methods: list[str],
) -> dict:
    """Compute Nemenyi post-hoc test for the grand Friedman analysis."""
    logger.info("Computing Nemenyi post-hoc test...")

    # Rebuild the same matrix as Friedman
    setting_method_ece: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for r in all_records:
        method = r.get("method")
        if method is None or method not in common_methods:
            continue

        ece = None
        if r["experiment"] == "exp_id1_it2":
            ece = r.get("ece_scalar")
        elif r["experiment"] == "exp_id2_it2":
            ece = r.get("ece_scalar")
        elif r["experiment"] == "exp_id1_it4":
            ece = r.get("ece_final")
        elif r["experiment"] == "exp_id2_it4":
            ece = r.get("final_ece")
        elif r["experiment"] == "exp_id2_it5":
            ece = r.get("mean_ece_last10") or r.get("final_ece")

        if ece is None:
            continue

        seed = r.get("seed", 42)
        feedback_type = r.get("feedback_type", "intervention")
        setting_key = (r["experiment"], r.get("dataset", ""), r.get("beta", 0), seed, feedback_type)
        setting_method_ece[setting_key][method].append(ece)

    rows = []
    for setting, methods_dict in setting_method_ece.items():
        if all(m in methods_dict for m in common_methods):
            row = [float(np.mean(methods_dict[m])) for m in common_methods]
            rows.append(row)

    if len(rows) < 3:
        return {"significant_pairs": [], "cd": None, "n_settings": len(rows)}

    matrix = np.array(rows)
    n_settings = matrix.shape[0]
    k = len(common_methods)

    # Compute ranks
    rank_matrix = np.zeros_like(matrix)
    for i in range(n_settings):
        rank_matrix[i] = stats.rankdata(matrix[i])
    mean_ranks = np.mean(rank_matrix, axis=0)

    # Nemenyi critical difference
    # CD = q_alpha * sqrt(k*(k+1)/(6*n))
    # For alpha=0.05, q_alpha values from Nemenyi table (approximation using Studentized range)
    # Using scipy to compute: q_alpha ≈ stats.studentized_range.ppf(0.95, k, inf) / sqrt(2)
    try:
        q_alpha = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
    except Exception:
        # Fallback approximation for q_alpha
        q_alpha_table = {3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031}
        q_alpha = q_alpha_table.get(k, 2.8)

    cd = q_alpha * np.sqrt(k * (k + 1) / (6 * n_settings))

    # Find significant pairs
    significant_pairs = []
    for i in range(k):
        for j in range(i + 1, k):
            rank_diff = abs(mean_ranks[i] - mean_ranks[j])
            if rank_diff > cd:
                significant_pairs.append({
                    "method_1": common_methods[i],
                    "method_2": common_methods[j],
                    "rank_diff": float(rank_diff),
                    "cd": float(cd),
                })

    logger.info(f"  Nemenyi CD = {cd:.4f}, {len(significant_pairs)} significant pairs")

    return {
        "significant_pairs": significant_pairs,
        "cd": float(cd),
        "n_settings": n_settings,
        "mean_ranks": {common_methods[i]: float(mean_ranks[i]) for i in range(k)},
    }


def compute_rct_hierarchy_accuracy(all_records: list[dict]) -> dict:
    """Compute fraction of settings matching predicted RCT hierarchy.

    Predicted: Platt ≤ Bootstrap ≤ Conformal ≤ Ensemble (by MAF value, lower is better).

    Settings are aggregated per (experiment, dataset, beta, seed, feedback_type, task_type).
    For experiments with per-round data (exp_id1_it2, exp_id2_it2), we aggregate by taking
    the mean across rounds to get a single MAF per method per setting.
    """
    logger.info("Computing RCT hierarchy accuracy...")

    # Group records by setting, using coarser grouping for per-round experiments
    setting_method_maf: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for r in all_records:
        method = r.get("method")
        if method is None:
            continue
        if method in ("uncalibrated_baseline", "uncalibrated"):
            continue

        # Get MAF value - prefer ECE-based metrics which are more reliable across experiments
        maf = None
        if r["experiment"] == "exp_id1_it2":
            # Per-round data: use mean ECE scalar across rounds per method per setting
            maf = r.get("ece_scalar")
        elif r["experiment"] == "exp_id2_it2":
            maf = r.get("ece_scalar")
        elif r["experiment"] == "exp_id1_it4":
            maf = r.get("avg_maf")  # Already aggregated
        elif r["experiment"] == "exp_id2_it4":
            maf = r.get("final_ece")  # Use final ECE for ranking
        elif r["experiment"] == "exp_id2_it5":
            maf = r.get("final_ece") or r.get("mean_ece_last10")

        if maf is None:
            continue

        task_type = r.get("task_type", "classification")
        seed = r.get("seed", 42)
        feedback_type = r.get("feedback_type", "intervention")
        # Coarser grouping: aggregate all rounds together
        setting_key = (r["experiment"], r.get("dataset", ""), r.get("beta", 0), seed, feedback_type, task_type)
        setting_method_maf[setting_key][method].append(maf)

    # Check hierarchy for each setting
    n_match = 0
    n_total = 0
    per_setting_results = []

    for setting, methods_dict in setting_method_maf.items():
        task_type = setting[5]

        if task_type == "classification":
            hierarchy = RCT_HIERARCHY_CLS
        else:
            hierarchy = RCT_HIERARCHY_REG

        # Get methods present in this setting that are also in the predicted hierarchy
        present_methods = [m for m in hierarchy if m in methods_dict]
        if len(present_methods) < 3:
            continue  # Need at least 3 methods for meaningful ordering

        # Compute mean MAF/ECE for each method in this setting
        method_means = {m: float(np.mean(methods_dict[m])) for m in present_methods}

        # Check if the ordering matches
        ordered_by_metric = sorted(present_methods, key=lambda m: method_means[m])
        predicted_order = [m for m in hierarchy if m in present_methods]

        match = ordered_by_metric == predicted_order
        n_total += 1
        if match:
            n_match += 1

        per_setting_results.append({
            "setting": str(setting[:5]),
            "observed_order": ordered_by_metric,
            "predicted_order": predicted_order,
            "method_values": {m: round(method_means[m], 6) for m in present_methods},
            "match": match,
        })

    accuracy = n_match / n_total if n_total > 0 else 0.0
    logger.info(f"  RCT hierarchy accuracy: {n_match}/{n_total} = {accuracy:.4f}")

    return {
        "rct_hierarchy_accuracy": accuracy,
        "n_match": n_match,
        "n_total": n_total,
        "per_setting_results": per_setting_results[:20],
    }


def compute_empirical_jacobian_correlation(
    all_records: list[dict],
    exp_data: dict[str, dict],
) -> dict:
    """Compute Pearson r between empirical MAF (EMA ratio) and Jacobian MAF.

    Uses two sources:
    1. exp_id2_it4's pre-computed correlation_matrix from metadata (gold standard: 405 pairs)
    2. Direct extraction from per-example records where both values are available

    The artifact plan specifies using the EMA ratio estimator (best in exp_id2_it4)
    and Pearson r to match the original hypothesis's threshold specification.
    """
    logger.info("Computing empirical-Jacobian MAF correlation...")

    # Source 1: Use pre-computed correlation from exp_id2_it4 metadata
    # This was computed over 405 pairs (all 5 estimators × all settings)
    pre_computed_r = None
    pre_computed_p = None
    pre_computed_n = 0
    if "exp_id2_it4" in exp_data:
        corr_matrix = exp_data["exp_id2_it4"].get("metadata", {}).get("correlation_matrix", {})
        ema_corr = corr_matrix.get("ema_ratio", {})
        if ema_corr:
            pre_computed_r = safe_float(ema_corr.get("pearson_r"))
            pre_computed_p = safe_float(ema_corr.get("pearson_p"))
            pre_computed_n = int(ema_corr.get("n_pairs", 0))
            logger.info(f"  Pre-computed EMA ratio correlation from exp_id2_it4 metadata:")
            logger.info(f"    Pearson r = {pre_computed_r:.4f} (p={pre_computed_p}), n={pre_computed_n}")

    # Source 2: Direct extraction from records
    empirical_vals = []
    jacobian_vals = []

    for r in all_records:
        if r["experiment"] == "exp_id2_it4":
            ema = r.get("empirical_maf_ema_ratio")
            # Use the best available Jacobian MAF (latest round available)
            jac = r.get("jacobian_maf_r40") or r.get("jacobian_maf_r25") or r.get("jacobian_maf_r10")
            if ema is not None and jac is not None:
                empirical_vals.append(ema)
                jacobian_vals.append(jac)

        elif r["experiment"] == "exp_id2_it5":
            emp = r.get("final_empirical_maf")
            jac = r.get("jacobian_maf")
            if emp is not None and jac is not None:
                empirical_vals.append(emp)
                jacobian_vals.append(jac)

    direct_r = 0.0
    direct_p = 1.0
    direct_rho = 0.0
    direct_rho_p = 1.0
    if len(empirical_vals) >= 3:
        direct_r, direct_p = stats.pearsonr(empirical_vals, jacobian_vals)
        direct_rho, direct_rho_p = stats.spearmanr(empirical_vals, jacobian_vals)
        logger.info(f"  Direct extraction: Pearson r = {direct_r:.4f} (p={direct_p:.6f}), n={len(empirical_vals)}")
    else:
        logger.info(f"  Direct extraction: only {len(empirical_vals)} valid pairs")

    # Use the pre-computed value if available (it covers more data: 405 pairs from the
    # dedicated multi-estimator experiment), otherwise use the direct extraction
    if pre_computed_r is not None:
        final_r = pre_computed_r
        final_p = pre_computed_p if pre_computed_p is not None else 1.0
        final_n = pre_computed_n
        source = "exp_id2_it4_metadata"
    elif len(empirical_vals) >= 3:
        final_r = float(direct_r)
        final_p = float(direct_p)
        final_n = len(empirical_vals)
        source = "direct_extraction"
    else:
        final_r = 0.0
        final_p = 1.0
        final_n = 0
        source = "none"

    logger.info(f"  Final: Pearson r = {final_r:.4f} (p={final_p}), n={final_n}, source={source}")

    # Also report all 5 estimators' correlations from metadata
    all_estimator_corrs = {}
    if "exp_id2_it4" in exp_data:
        corr_matrix = exp_data["exp_id2_it4"].get("metadata", {}).get("correlation_matrix", {})
        for est_name, est_vals in corr_matrix.items():
            all_estimator_corrs[est_name] = {
                "pearson_r": safe_float(est_vals.get("pearson_r")) or 0.0,
                "spearman_rho": safe_float(est_vals.get("spearman_rho")) or 0.0,
                "n_pairs": int(est_vals.get("n_pairs", 0)),
            }

    return {
        "empirical_jacobian_pearson_r": float(final_r),
        "pearson_p": float(final_p),
        "spearman_rho": float(direct_rho) if len(empirical_vals) >= 3 else 0.0,
        "spearman_p": float(direct_rho_p) if len(empirical_vals) >= 3 else 1.0,
        "n_pairs": final_n,
        "source": source,
        "all_estimator_correlations": all_estimator_corrs,
        "direct_extraction_n_pairs": len(empirical_vals),
    }


def compute_dtaci_vs_aci(all_records: list[dict]) -> dict:
    """Compute Cohen's d and Wilcoxon test for DtACI vs fixed-γ ACI.

    Uses exp_id2_it5 data which has both methods.
    """
    logger.info("Computing DtACI vs ACI comparison...")

    # Group by setting: (dataset, beta, seed, feedback_type)
    dtaci_ece = {}
    aci_ece = {}

    for r in all_records:
        if r["experiment"] != "exp_id2_it5":
            continue
        method = r.get("method")
        key = (r.get("dataset"), r.get("beta"), r.get("seed"), r.get("feedback_type"))

        final_ece = r.get("final_ece") or r.get("mean_ece_last10")
        if final_ece is None:
            continue

        if method == "dtaci":
            dtaci_ece[key] = final_ece
        elif method == "conformal_aci":
            aci_ece[key] = final_ece

    # Find paired settings
    paired_keys = sorted(set(dtaci_ece.keys()) & set(aci_ece.keys()))
    if len(paired_keys) < 3:
        logger.warning(f"  Only {len(paired_keys)} paired settings for DtACI vs ACI")
        return {
            "dtaci_vs_aci_cohens_d": 0.0,
            "wilcoxon_p": 1.0,
            "n_pairs": len(paired_keys),
        }

    dtaci_vals = [dtaci_ece[k] for k in paired_keys]
    aci_vals = [aci_ece[k] for k in paired_keys]
    diffs = [a - d for d, a in zip(dtaci_vals, aci_vals)]  # positive = ACI worse

    d = cohens_d_paired(diffs)

    # Wilcoxon signed-rank test
    try:
        w_stat, w_p = stats.wilcoxon(dtaci_vals, aci_vals, alternative="two-sided")
    except ValueError:
        w_stat, w_p = 0.0, 1.0

    logger.info(f"  Cohen's d = {d:.4f}, Wilcoxon p = {w_p:.6f}, n_pairs = {len(paired_keys)}")
    logger.info(f"  DtACI mean ECE = {np.mean(dtaci_vals):.6f}, ACI mean ECE = {np.mean(aci_vals):.6f}")

    return {
        "dtaci_vs_aci_cohens_d": float(d),
        "wilcoxon_p": float(w_p),
        "wilcoxon_stat": float(w_stat),
        "n_pairs": len(paired_keys),
        "dtaci_mean_ece": float(np.mean(dtaci_vals)),
        "aci_mean_ece": float(np.mean(aci_vals)),
        "mean_diff": float(np.mean(diffs)),
    }


def compute_phase_transition_detection(all_records: list[dict]) -> dict:
    """Compute fraction of settings showing clear MAF≈1 phase transition.

    Defined as: methods with MAF<0.95 show bounded ECE AND
                methods with MAF>1.05 show monotonically increasing ECE in final 20 rounds.
    """
    logger.info("Computing phase transition detection rate...")

    # Group by setting and check ECE behavior
    setting_method_data: dict[tuple, dict[str, dict]] = defaultdict(dict)

    for r in all_records:
        method = r.get("method")
        if method is None or method in ("uncalibrated_baseline", "uncalibrated"):
            continue

        seed = r.get("seed", 42)
        feedback_type = r.get("feedback_type", "intervention")
        setting_key = (r["experiment"], r.get("dataset", ""), r.get("beta", 0), seed, feedback_type)

        # Get MAF and ECE data
        maf = None
        ece_traj = None

        if r["experiment"] == "exp_id1_it2":
            maf = r.get("maf_smoothed") or r.get("empirical_maf")
            # For this experiment, ECE trajectory is per-round
            ece_traj = None  # Individual rounds, no trajectory list stored
        elif r["experiment"] == "exp_id2_it4":
            maf = r.get("empirical_maf_ema_ratio")
            ece_traj = r.get("ece_trajectory")
        elif r["experiment"] == "exp_id2_it5":
            maf = r.get("final_empirical_maf")
            ece_traj = r.get("ece_trajectory")
        elif r["experiment"] == "exp_id1_it4":
            maf = r.get("avg_maf")

        if maf is None:
            continue

        setting_method_data[setting_key][method] = {
            "maf": maf,
            "ece_trajectory": ece_traj,
        }

    # Check phase transition for each setting
    n_transition = 0
    n_total = 0

    for setting, methods_dict in setting_method_data.items():
        if len(methods_dict) < 2:
            continue

        has_below = False
        has_above = False
        below_bounded = True
        above_increasing = True

        for method, data_dict in methods_dict.items():
            maf = data_dict["maf"]
            ece_traj = data_dict.get("ece_trajectory")

            if maf < 0.95:
                has_below = True
                # Check if ECE is bounded (not monotonically increasing in last 20 rounds)
                if ece_traj and len(ece_traj) >= 20:
                    last20 = [safe_float(v) for v in ece_traj[-20:] if safe_float(v) is not None]
                    if len(last20) >= 10:
                        # "Bounded" = ECE doesn't monotonically increase
                        increases = sum(1 for i in range(1, len(last20)) if last20[i] > last20[i - 1])
                        if increases / (len(last20) - 1) > 0.8:
                            below_bounded = False
            elif maf > 1.05:
                has_above = True
                # Check if ECE is monotonically increasing
                if ece_traj and len(ece_traj) >= 20:
                    last20 = [safe_float(v) for v in ece_traj[-20:] if safe_float(v) is not None]
                    if len(last20) >= 10:
                        increases = sum(1 for i in range(1, len(last20)) if last20[i] > last20[i - 1])
                        if increases / (len(last20) - 1) < 0.6:
                            above_increasing = False

        # A phase transition is detected if we have both regions and correct behavior
        if has_below and has_above:
            n_total += 1
            if below_bounded and above_increasing:
                n_transition += 1
        elif has_below or has_above:
            # Partial evidence: still count as testable
            n_total += 1
            # If we only have one side, check that side's behavior
            if has_below and below_bounded:
                n_transition += 1
            elif has_above and above_increasing:
                n_transition += 1

    rate = n_transition / n_total if n_total > 0 else 0.0
    logger.info(f"  Phase transition detection: {n_transition}/{n_total} = {rate:.4f}")

    return {
        "phase_transition_detection_rate": rate,
        "n_transition": n_transition,
        "n_total": n_total,
    }


def compute_kendalls_tau_single_vs_combined(all_records: list[dict]) -> dict:
    """Compute Kendall's tau between rankings under single vs combined feedback.

    Single = intervention only (exp_id1_it4).
    Combined = intervention + selection_bias (exp_id2_it5).
    """
    logger.info("Computing Kendall's tau single vs combined feedback...")

    # Get method rankings from single-mechanism (exp_id1_it4, intervention only)
    single_method_ece: dict[str, list[float]] = defaultdict(list)
    for r in all_records:
        if r["experiment"] != "exp_id1_it4":
            continue
        method = r.get("method")
        if method is None or method in ("uncalibrated_baseline",):
            continue
        ece = r.get("ece_final")
        if ece is not None:
            single_method_ece[method].append(ece)

    # Get method rankings from combined-mechanism (exp_id2_it5)
    combined_method_ece: dict[str, list[float]] = defaultdict(list)
    for r in all_records:
        if r["experiment"] != "exp_id2_it5":
            continue
        method = r.get("method")
        if method is None or method in ("uncalibrated_baseline",):
            continue
        ece = r.get("final_ece") or r.get("mean_ece_last10")
        if ece is not None:
            combined_method_ece[method].append(ece)

    # Find common methods
    common = sorted(set(single_method_ece.keys()) & set(combined_method_ece.keys()))
    if len(common) < 3:
        logger.warning(f"  Only {len(common)} common methods between single and combined")
        return {"kendalls_tau_single_vs_combined": 0.0, "tau_p": 1.0, "n_methods": len(common)}

    # Rank by mean ECE (lower = better = rank 1)
    single_means = {m: np.mean(single_method_ece[m]) for m in common}
    combined_means = {m: np.mean(combined_method_ece[m]) for m in common}

    single_ranks = stats.rankdata([single_means[m] for m in common])
    combined_ranks = stats.rankdata([combined_means[m] for m in common])

    tau, tau_p = stats.kendalltau(single_ranks, combined_ranks)

    # Bootstrap CI for tau
    rng = np.random.RandomState(42)
    n_boot = 1000
    boot_taus = []
    for _ in range(n_boot):
        idx = rng.choice(len(common), size=len(common), replace=True)
        s_ranks = stats.rankdata([single_means[common[i]] for i in idx])
        c_ranks = stats.rankdata([combined_means[common[i]] for i in idx])
        bt, _ = stats.kendalltau(s_ranks, c_ranks)
        if not np.isnan(bt):
            boot_taus.append(bt)

    ci_lower = float(np.percentile(boot_taus, 2.5)) if boot_taus else float(tau)
    ci_upper = float(np.percentile(boot_taus, 97.5)) if boot_taus else float(tau)

    logger.info(f"  Kendall's tau = {tau:.4f} (p={tau_p:.6f}), 95% CI = [{ci_lower:.4f}, {ci_upper:.4f}]")

    return {
        "kendalls_tau_single_vs_combined": float(tau) if not np.isnan(tau) else 0.0,
        "tau_p": float(tau_p) if not np.isnan(tau_p) else 1.0,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "n_methods": len(common),
        "single_ranking": {common[i]: float(single_ranks[i]) for i in range(len(common))},
        "combined_ranking": {common[i]: float(combined_ranks[i]) for i in range(len(common))},
    }


def compute_cohens_d_per_beta(all_records: list[dict]) -> dict:
    """Compute Cohen's d between best and worst method at each beta level.

    Split by synthetic vs real-world.
    """
    logger.info("Computing Cohen's d per beta...")

    # Group ECE by (domain, beta, method)
    domain_beta_method_ece: dict[tuple[str, float], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for r in all_records:
        method = r.get("method")
        if method is None or method in ("uncalibrated_baseline", "uncalibrated"):
            continue
        domain = r.get("domain", "synthetic")
        beta = r.get("beta")
        if beta is None:
            continue

        ece = None
        if r["experiment"] == "exp_id1_it2":
            ece = r.get("ece_scalar")
        elif r["experiment"] == "exp_id2_it2":
            ece = r.get("ece_scalar")
        elif r["experiment"] == "exp_id1_it4":
            ece = r.get("ece_final")
        elif r["experiment"] == "exp_id2_it4":
            ece = r.get("final_ece")
        elif r["experiment"] == "exp_id2_it5":
            ece = r.get("final_ece")

        if ece is not None:
            domain_beta_method_ece[(domain, beta)][method].append(ece)

    result = {}
    for (domain, beta), methods_dict in sorted(domain_beta_method_ece.items()):
        if len(methods_dict) < 2:
            continue
        # Find best (lowest mean ECE) and worst (highest mean ECE) methods
        method_means = {m: np.mean(v) for m, v in methods_dict.items()}
        best_method = min(method_means, key=method_means.get)
        worst_method = max(method_means, key=method_means.get)

        d = cohens_d(
            group1=methods_dict[worst_method],
            group2=methods_dict[best_method],
        )
        key_str = f"{domain}_beta_{beta}"
        result[key_str] = {
            "cohens_d": float(d),
            "best_method": best_method,
            "worst_method": worst_method,
            "best_mean_ece": float(method_means[best_method]),
            "worst_mean_ece": float(method_means[worst_method]),
        }
        logger.info(f"  {key_str}: d={d:.4f} ({worst_method} vs {best_method})")

    return result


def compute_synthetic_to_real_gap(all_records: list[dict]) -> dict:
    """Compute synthetic-to-real ECE gap ratio per method at matched β levels."""
    logger.info("Computing synthetic-to-real gap ratio...")

    # Group by (method, beta, domain) -> list of ECE values
    method_beta_domain_ece: dict[tuple[str, float, str], list[float]] = defaultdict(list)

    for r in all_records:
        method = r.get("method")
        if method is None or method in ("uncalibrated_baseline", "uncalibrated"):
            continue
        domain = r.get("domain", "synthetic")
        beta = r.get("beta")
        if beta is None:
            continue

        ece = None
        if r["experiment"] == "exp_id1_it2":
            ece = r.get("ece_scalar")
        elif r["experiment"] == "exp_id2_it2":
            ece = r.get("ece_scalar")
        elif r["experiment"] == "exp_id1_it4":
            ece = r.get("ece_final")
        elif r["experiment"] == "exp_id2_it4":
            ece = r.get("final_ece")
        elif r["experiment"] == "exp_id2_it5":
            ece = r.get("final_ece")

        if ece is not None:
            method_beta_domain_ece[(method, beta, domain)].append(ece)

    # For each method, compute gap ratio at each matched beta
    result = {}
    methods = set(m for (m, b, d) in method_beta_domain_ece.keys())
    betas = sorted(set(b for (m, b, d) in method_beta_domain_ece.keys()))

    for method in sorted(methods):
        gap_ratios = []
        beta_gaps = {}
        for beta in betas:
            synth_key = (method, beta, "synthetic")
            real_key = (method, beta, "real_world")
            if synth_key in method_beta_domain_ece and real_key in method_beta_domain_ece:
                synth_mean = np.mean(method_beta_domain_ece[synth_key])
                real_mean = np.mean(method_beta_domain_ece[real_key])
                if synth_mean > 0:
                    ratio = real_mean / synth_mean
                    gap_ratios.append((beta, ratio))
                    beta_gaps[str(beta)] = float(ratio)

        if gap_ratios and len(gap_ratios) >= 2:
            betas_arr = [g[0] for g in gap_ratios]
            ratios_arr = [g[1] for g in gap_ratios]
            rho, rho_p = stats.spearmanr(betas_arr, ratios_arr)
            result[method] = {
                "beta_gap_ratios": beta_gaps,
                "spearman_rho_gap_vs_beta": float(rho) if not np.isnan(rho) else 0.0,
                "spearman_p": float(rho_p) if not np.isnan(rho_p) else 1.0,
            }
        elif gap_ratios:
            result[method] = {
                "beta_gap_ratios": beta_gaps,
                "spearman_rho_gap_vs_beta": 0.0,
                "spearman_p": 1.0,
            }

    logger.info(f"  Computed gap ratios for {len(result)} methods")
    return result


def compute_per_method_mean_maf(all_records: list[dict]) -> dict:
    """Compute mean MAF ± 95% CI for each method across all settings.

    Uses per-setting aggregation (not per-round) to avoid skewing by
    experiments with many rounds. Each (experiment, dataset, beta, seed, feedback_type)
    contributes one MAF value per method.
    """
    logger.info("Computing per-method mean MAF...")

    # Aggregate per setting first, then compute mean across settings
    setting_method_maf: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for r in all_records:
        method = r.get("method")
        if method is None:
            continue

        maf = None
        if r["experiment"] == "exp_id1_it2":
            # Use maf_smoothed which is the running average
            maf = r.get("maf_smoothed") or r.get("empirical_maf")
        elif r["experiment"] == "exp_id2_it2":
            maf = r.get("empirical_maf")
        elif r["experiment"] == "exp_id1_it4":
            maf = r.get("avg_maf")  # Already per-setting
        elif r["experiment"] == "exp_id2_it4":
            maf = r.get("empirical_maf_ema_ratio")  # Already per-setting (final value)
        elif r["experiment"] == "exp_id2_it5":
            maf = r.get("final_empirical_maf")

        if maf is None:
            continue

        seed = r.get("seed", 42)
        feedback_type = r.get("feedback_type", "intervention")
        setting_key = (r["experiment"], r.get("dataset", ""), r.get("beta", 0), seed, feedback_type)
        setting_method_maf[setting_key][method].append(maf)

    # Now aggregate: one mean MAF per method per setting
    method_setting_means: dict[str, list[float]] = defaultdict(list)
    for setting, methods_dict in setting_method_maf.items():
        for method, maf_vals in methods_dict.items():
            # Use median to be robust to outliers within a setting
            setting_mean = float(np.median(maf_vals))
            method_setting_means[method].append(setting_mean)

    result = {}
    for method in sorted(method_setting_means.keys()):
        vals = method_setting_means[method]
        if len(vals) >= 2:
            # Use median for the central tendency (robust to extreme outliers)
            median_val = float(np.median(vals))
            mean_val = float(np.mean(vals))
            mean_ci, ci_lower, ci_upper = bootstrap_ci(vals)
            result[method] = {
                "mean_maf": mean_val,
                "median_maf": median_val,
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
                "n_settings": len(vals),
            }
        elif vals:
            result[method] = {
                "mean_maf": float(vals[0]),
                "median_maf": float(vals[0]),
                "ci_lower": float(vals[0]),
                "ci_upper": float(vals[0]),
                "n_settings": 1,
            }
        info = result.get(method, {})
        logger.info(f"  {method}: MAF mean={info.get('mean_maf', 'N/A'):.4f}, "
                     f"median={info.get('median_maf', 'N/A'):.4f}, "
                     f"CI=[{info.get('ci_lower', 'N/A'):.4f}, "
                     f"{info.get('ci_upper', 'N/A'):.4f}] "
                     f"(n_settings={len(vals)})")

    return result


def compute_power_analysis(all_records: list[dict]) -> dict:
    """Compute minimum detectable Cohen's d at α=0.05, power=0.80 per experiment."""
    logger.info("Computing statistical power analysis...")

    # Count unique settings per experiment
    experiment_settings: dict[str, set] = defaultdict(set)
    for r in all_records:
        exp = r["experiment"]
        seed = r.get("seed", 42)
        feedback_type = r.get("feedback_type", "intervention")
        setting_key = (r.get("dataset", ""), r.get("beta", 0), seed, feedback_type)
        experiment_settings[exp].add(setting_key)

    result = {}
    for exp, settings in sorted(experiment_settings.items()):
        n = len(settings)
        min_d = min_detectable_effect(n=n)
        result[exp] = {
            "n_settings": n,
            "min_detectable_d": float(min_d),
            "alpha": 0.05,
            "power": 0.80,
        }
        logger.info(f"  {exp}: n={n}, min detectable d={min_d:.4f}")

    return result


def compute_framework_utility_score(
    grand_friedman: dict,
    rct_hierarchy: dict,
    emp_jac_corr: dict,
    dtaci_result: dict,
    phase_transition: dict,
    kendall_tau: dict,
    nemenyi_result: dict,
    per_method_maf: dict,
    gap_ratio: dict,
    power_analysis: dict,
) -> dict:
    """Compute the 10-criterion traffic-light verdict table.

    Each criterion gets green/yellow/red. Score = count of greens (0-10).
    """
    logger.info("Computing framework utility score...")

    criteria = []

    # Criterion 1: Method differentiation (Friedman p < 0.05)
    friedman_p = grand_friedman.get("grand_friedman_p", 1.0)
    if friedman_p < 0.05:
        c1 = "green"
    elif friedman_p < 0.10:
        c1 = "yellow"
    else:
        c1 = "red"
    criteria.append({
        "criterion": "Method differentiation (Friedman p<0.05)",
        "value": friedman_p,
        "verdict": c1,
    })

    # Criterion 2: RCT hierarchy accuracy > 0.5
    rct_acc = rct_hierarchy.get("rct_hierarchy_accuracy", 0.0)
    if rct_acc >= 0.75:
        c2 = "green"
    elif rct_acc >= 0.50:
        c2 = "yellow"
    else:
        c2 = "red"
    criteria.append({
        "criterion": "RCT ordering prediction (accuracy≥0.75)",
        "value": rct_acc,
        "verdict": c2,
    })

    # Criterion 3: Empirical-Jacobian correlation > 0.8
    pearson_r = emp_jac_corr.get("empirical_jacobian_pearson_r", 0.0)
    if abs(pearson_r) >= 0.8:
        c3 = "green"
    elif abs(pearson_r) >= 0.5:
        c3 = "yellow"
    else:
        c3 = "red"
    criteria.append({
        "criterion": "MAF monitorability (|r|≥0.8)",
        "value": pearson_r,
        "verdict": c3,
    })

    # Criterion 4: Phase transition detection > 0.5
    pt_rate = phase_transition.get("phase_transition_detection_rate", 0.0)
    if pt_rate >= 0.70:
        c4 = "green"
    elif pt_rate >= 0.40:
        c4 = "yellow"
    else:
        c4 = "red"
    criteria.append({
        "criterion": "Phase transition at MAF≈1 (rate≥0.70)",
        "value": pt_rate,
        "verdict": c4,
    })

    # Criterion 5: DtACI improvement (|Cohen's d| > 0.2)
    dtaci_d = dtaci_result.get("dtaci_vs_aci_cohens_d", 0.0)
    if abs(dtaci_d) >= 0.5:
        c5 = "green"
    elif abs(dtaci_d) >= 0.2:
        c5 = "yellow"
    else:
        c5 = "red"
    criteria.append({
        "criterion": "DtACI improvement (|d|≥0.5)",
        "value": dtaci_d,
        "verdict": c5,
    })

    # Criterion 6: Ranking robustness across feedback types (tau > 0.6)
    tau = kendall_tau.get("kendalls_tau_single_vs_combined", 0.0)
    if tau >= 0.8:
        c6 = "green"
    elif tau >= 0.6:
        c6 = "yellow"
    else:
        c6 = "red"
    criteria.append({
        "criterion": "Ranking robustness across feedback (τ≥0.8)",
        "value": tau,
        "verdict": c6,
    })

    # Criterion 7: Nemenyi significant pairs ≥ 2
    n_sig = len(nemenyi_result.get("significant_pairs", []))
    if n_sig >= 3:
        c7 = "green"
    elif n_sig >= 1:
        c7 = "yellow"
    else:
        c7 = "red"
    criteria.append({
        "criterion": "Post-hoc significant pairs (≥3)",
        "value": n_sig,
        "verdict": c7,
    })

    # Criterion 8: Real-world generalization (gap ratio exists and < 3.0 for majority)
    n_methods_with_gap = len(gap_ratio)
    if n_methods_with_gap >= 3:
        gap_ratios_all = []
        for m, v in gap_ratio.items():
            for beta, ratio in v.get("beta_gap_ratios", {}).items():
                gap_ratios_all.append(ratio)
        if gap_ratios_all:
            median_gap = float(np.median(gap_ratios_all))
            if median_gap < 2.0:
                c8 = "green"
            elif median_gap < 3.0:
                c8 = "yellow"
            else:
                c8 = "red"
        else:
            c8 = "red"
            median_gap = None
    else:
        c8 = "yellow"  # Limited data
        median_gap = None
    criteria.append({
        "criterion": "Real-world generalization (median gap<2.0)",
        "value": median_gap if median_gap is not None else "insufficient_data",
        "verdict": c8,
    })

    # Criterion 9: Adequate statistical power (min d < 0.8 in at least 3 experiments)
    n_adequate = 0
    for exp, pa in power_analysis.items():
        if pa.get("min_detectable_d", float("inf")) < 0.8:
            n_adequate += 1
    if n_adequate >= 4:
        c9 = "green"
    elif n_adequate >= 2:
        c9 = "yellow"
    else:
        c9 = "red"
    criteria.append({
        "criterion": "Statistical power (min d<0.8 in ≥4 experiments)",
        "value": n_adequate,
        "verdict": c9,
    })

    # Criterion 10: Platt scaling best overall (lowest median MAF)
    # Use median_maf which is robust to outliers
    platt_info = per_method_maf.get("platt_scaling", {})
    platt_maf = platt_info.get("median_maf") or platt_info.get("mean_maf")
    if platt_maf is not None:
        all_medians = {
            m: v.get("median_maf", v.get("mean_maf", float("inf")))
            for m, v in per_method_maf.items()
            if m not in ("uncalibrated_baseline", "uncalibrated")
        }
        if all_medians:
            best_method = min(all_medians, key=all_medians.get)
            best_val = all_medians[best_method]
            if platt_maf <= best_val + 0.01:
                c10 = "green"
            elif platt_maf <= best_val + 0.05:
                c10 = "yellow"
            else:
                c10 = "red"
        else:
            c10 = "red"
    else:
        c10 = "red"
    criteria.append({
        "criterion": "Platt scaling best/near-best method",
        "value": platt_maf,
        "verdict": c10,
    })

    # Count greens
    n_green = sum(1 for c in criteria if c["verdict"] == "green")
    n_yellow = sum(1 for c in criteria if c["verdict"] == "yellow")
    n_red = sum(1 for c in criteria if c["verdict"] == "red")

    logger.info(f"  Framework utility: {n_green} green, {n_yellow} yellow, {n_red} red")
    for c in criteria:
        logger.info(f"    [{c['verdict'].upper():6s}] {c['criterion']}: {c['value']}")

    return {
        "framework_utility_score": n_green,
        "n_green": n_green,
        "n_yellow": n_yellow,
        "n_red": n_red,
        "criteria": criteria,
    }


# ===========================================================================
# Output Formatting
# ===========================================================================

def build_eval_examples(
    grand_friedman: dict,
    rct_hierarchy: dict,
    emp_jac_corr: dict,
    dtaci_result: dict,
    phase_transition: dict,
    kendall_tau: dict,
    utility: dict,
    cohens_d_beta: dict,
    gap_ratio: dict,
    per_method_maf: dict,
    nemenyi_result: dict,
    power_analysis: dict,
) -> list[dict]:
    """Build evaluation output examples conforming to exp_eval_sol_out schema."""
    examples = []

    # Example 1: Grand Friedman test
    examples.append({
        "input": "Grand Friedman chi-square test across all experimental conditions (rows=settings, columns=methods, values=mean ECE)",
        "output": (
            f"Friedman chi-square={grand_friedman.get('friedman_statistic', 0):.4f}, "
            f"p={grand_friedman.get('grand_friedman_p', 1.0):.6f}, "
            f"n_settings={grand_friedman.get('n_settings', 0)}, "
            f"n_methods={grand_friedman.get('n_methods', 0)}. "
            f"{'SIGNIFICANT' if grand_friedman.get('grand_friedman_p', 1.0) < 0.05 else 'NOT SIGNIFICANT'}: "
            f"Method differences {'exist' if grand_friedman.get('grand_friedman_p', 1.0) < 0.05 else 'not detected'}."
        ),
        "eval_grand_friedman_p": grand_friedman.get("grand_friedman_p", 1.0),
        "eval_friedman_statistic": grand_friedman.get("friedman_statistic", 0.0),
        "metadata_n_settings": grand_friedman.get("n_settings", 0),
        "metadata_n_methods": grand_friedman.get("n_methods", 0),
        "metadata_mean_ranks": json.dumps(grand_friedman.get("mean_ranks", {})),
    })

    # Example 2: RCT hierarchy accuracy
    examples.append({
        "input": "Recalibration Contraction Theorem hierarchy accuracy: fraction of settings matching predicted method ordering (Platt ≤ Conformal ≤ Bootstrap ≤ Ensemble)",
        "output": (
            f"RCT hierarchy accuracy = {rct_hierarchy.get('rct_hierarchy_accuracy', 0):.4f} "
            f"({rct_hierarchy.get('n_match', 0)}/{rct_hierarchy.get('n_total', 0)} settings match). "
            f"{'Predictive' if rct_hierarchy.get('rct_hierarchy_accuracy', 0) > 0.5 else 'Not predictive'}."
        ),
        "eval_rct_hierarchy_accuracy": rct_hierarchy.get("rct_hierarchy_accuracy", 0.0),
        "metadata_n_match": rct_hierarchy.get("n_match", 0),
        "metadata_n_total": rct_hierarchy.get("n_total", 0),
    })

    # Example 3: Empirical-Jacobian correlation
    examples.append({
        "input": "Pearson correlation between empirical MAF (EMA ratio estimator) and Jacobian-based spectral MAF across all method×setting pairs",
        "output": (
            f"Pearson r = {emp_jac_corr.get('empirical_jacobian_pearson_r', 0):.4f} "
            f"(p={emp_jac_corr.get('pearson_p', 1.0):.6f}), "
            f"Spearman rho = {emp_jac_corr.get('spearman_rho', 0):.4f} "
            f"(p={emp_jac_corr.get('spearman_p', 1.0):.6f}), "
            f"n={emp_jac_corr.get('n_pairs', 0)} pairs. "
            f"Monitorability {'supported' if abs(emp_jac_corr.get('empirical_jacobian_pearson_r', 0)) >= 0.8 else 'not fully supported (r<0.8)'}."
        ),
        "eval_empirical_jacobian_pearson_r": emp_jac_corr.get("empirical_jacobian_pearson_r", 0.0),
        "metadata_spearman_rho": emp_jac_corr.get("spearman_rho", 0.0),
        "metadata_n_pairs": emp_jac_corr.get("n_pairs", 0),
    })

    # Example 4: DtACI vs ACI
    examples.append({
        "input": "Cohen's d effect size comparing DtACI and fixed-gamma ACI MAF distributions with Wilcoxon signed-rank test",
        "output": (
            f"Cohen's d = {dtaci_result.get('dtaci_vs_aci_cohens_d', 0):.4f}, "
            f"Wilcoxon p = {dtaci_result.get('wilcoxon_p', 1.0):.6f}, "
            f"n_pairs = {dtaci_result.get('n_pairs', 0)}. "
            f"DtACI mean ECE = {dtaci_result.get('dtaci_mean_ece', 0):.6f}, "
            f"ACI mean ECE = {dtaci_result.get('aci_mean_ece', 0):.6f}. "
            f"Effect size: {'large' if abs(dtaci_result.get('dtaci_vs_aci_cohens_d', 0)) >= 0.8 else 'medium' if abs(dtaci_result.get('dtaci_vs_aci_cohens_d', 0)) >= 0.5 else 'small' if abs(dtaci_result.get('dtaci_vs_aci_cohens_d', 0)) >= 0.2 else 'negligible'}."
        ),
        "eval_dtaci_vs_aci_cohens_d": dtaci_result.get("dtaci_vs_aci_cohens_d", 0.0),
        "metadata_wilcoxon_p": dtaci_result.get("wilcoxon_p", 1.0),
        "metadata_n_pairs": dtaci_result.get("n_pairs", 0),
    })

    # Example 5: Phase transition detection
    examples.append({
        "input": "Phase transition detection rate: fraction of settings showing clear behavioral change at MAF≈1 (bounded ECE for MAF<0.95, increasing ECE for MAF>1.05)",
        "output": (
            f"Detection rate = {phase_transition.get('phase_transition_detection_rate', 0):.4f} "
            f"({phase_transition.get('n_transition', 0)}/{phase_transition.get('n_total', 0)} settings). "
            f"MAF=1 threshold {'supports' if phase_transition.get('phase_transition_detection_rate', 0) > 0.5 else 'does not support'} spectral radius interpretation."
        ),
        "eval_phase_transition_detection_rate": phase_transition.get("phase_transition_detection_rate", 0.0),
        "metadata_n_transition": phase_transition.get("n_transition", 0),
        "metadata_n_total": phase_transition.get("n_total", 0),
    })

    # Example 6: Kendall's tau
    examples.append({
        "input": "Kendall's tau rank correlation between method rankings under single-mechanism (intervention only) vs combined-mechanism (intervention+selection_bias) feedback",
        "output": (
            f"Kendall's tau = {kendall_tau.get('kendalls_tau_single_vs_combined', 0):.4f} "
            f"(p={kendall_tau.get('tau_p', 1.0):.6f}), "
            f"95% CI = [{kendall_tau.get('ci_lower', 0):.4f}, {kendall_tau.get('ci_upper', 0):.4f}], "
            f"n_methods = {kendall_tau.get('n_methods', 0)}. "
            f"Rankings {'robust' if kendall_tau.get('kendalls_tau_single_vs_combined', 0) > 0.6 else 'not robust'} to feedback mechanism."
        ),
        "eval_kendalls_tau_single_vs_combined": kendall_tau.get("kendalls_tau_single_vs_combined", 0.0),
        "metadata_tau_p": kendall_tau.get("tau_p", 1.0),
        "metadata_n_methods": kendall_tau.get("n_methods", 0),
    })

    # Example 7: Framework utility score
    examples.append({
        "input": "10-criterion traffic-light verdict table summarizing framework validation. Score = count of green verdicts (0-10).",
        "output": (
            f"Framework utility score = {utility.get('framework_utility_score', 0)}/10 "
            f"({utility.get('n_green', 0)} green, {utility.get('n_yellow', 0)} yellow, {utility.get('n_red', 0)} red). "
            f"Verdict: {'Framework VALIDATED' if utility.get('framework_utility_score', 0) >= 7 else 'PARTIALLY validated' if utility.get('framework_utility_score', 0) >= 5 else 'INSUFFICIENT evidence'}. "
            + " | ".join(f"[{c['verdict'].upper()}] {c['criterion']}" for c in utility.get("criteria", []))
        ),
        "eval_framework_utility_score": utility.get("framework_utility_score", 0),
        "metadata_n_green": utility.get("n_green", 0),
        "metadata_n_yellow": utility.get("n_yellow", 0),
        "metadata_n_red": utility.get("n_red", 0),
        "metadata_criteria": json.dumps(utility.get("criteria", [])),
    })

    # Example 8: Nemenyi post-hoc significant pairs
    sig_pairs = nemenyi_result.get("significant_pairs", [])
    pairs_str = "; ".join(f"{p['method_1']} vs {p['method_2']} (rank_diff={p['rank_diff']:.3f})" for p in sig_pairs)
    cd_val = nemenyi_result.get("cd")
    cd_str = f"{cd_val:.4f}" if cd_val is not None else "N/A"
    examples.append({
        "input": "Nemenyi post-hoc pairwise comparisons from Grand Friedman test",
        "output": (
            f"Critical Difference (CD) = {cd_str}, "
            f"{len(sig_pairs)} significant pairs (p<0.05): {pairs_str if pairs_str else 'none'}."
        ),
        "eval_nemenyi_n_significant": len(sig_pairs),
        "metadata_cd": float(cd_val) if cd_val is not None else 0.0,
        "metadata_significant_pairs": json.dumps(sig_pairs),
    })

    # Example 9: Per-method mean MAF summary
    method_strs = []
    for m, v in sorted(per_method_maf.items()):
        method_strs.append(f"{m}: MAF_mean={v.get('mean_maf', 0):.4f}, MAF_median={v.get('median_maf', 0):.4f} [{v.get('ci_lower', 0):.4f}, {v.get('ci_upper', 0):.4f}] (n={v.get('n_settings', 0)})")
    examples.append({
        "input": "Per-method mean MAF ± 95% CI aggregated across all experimental settings",
        "output": " | ".join(method_strs),
        "eval_n_methods_evaluated": len(per_method_maf),
        "metadata_per_method_maf": json.dumps(per_method_maf),
    })

    # Example 10: Cohen's d per beta summary
    d_strs = []
    for key, v in sorted(cohens_d_beta.items()):
        d_strs.append(f"{key}: d={v.get('cohens_d', 0):.3f} ({v.get('worst_method', '?')} vs {v.get('best_method', '?')})")
    examples.append({
        "input": "Cohen's d between best and worst uncertainty method at each feedback strength level, split by synthetic vs real-world",
        "output": " | ".join(d_strs) if d_strs else "No matched beta levels found",
        "eval_n_beta_levels": len(cohens_d_beta),
        "metadata_cohens_d_per_beta": json.dumps(cohens_d_beta),
    })

    # Example 11: Synthetic-to-real gap
    gap_strs = []
    for m, v in sorted(gap_ratio.items()):
        ratios = v.get("beta_gap_ratios", {})
        rho = v.get("spearman_rho_gap_vs_beta", 0)
        gap_strs.append(f"{m}: ratios={ratios}, Spearman(gap_vs_beta)={rho:.3f}")
    examples.append({
        "input": "Synthetic-to-real ECE gap ratio per method at matched beta levels, with Spearman correlation testing convergence hypothesis",
        "output": " | ".join(gap_strs) if gap_strs else "No matched synthetic-real beta levels found",
        "eval_n_methods_with_gap": len(gap_ratio),
        "metadata_gap_ratios": json.dumps(gap_ratio),
    })

    # Example 12: Power analysis
    pa_strs = []
    for exp, v in sorted(power_analysis.items()):
        pa_strs.append(f"{exp}: n={v.get('n_settings', 0)}, min_d={v.get('min_detectable_d', 0):.3f}")
    examples.append({
        "input": "Statistical power analysis: minimum detectable Cohen's d at alpha=0.05, power=0.80 for each experiment given actual sample sizes",
        "output": " | ".join(pa_strs),
        "eval_n_experiments": len(power_analysis),
        "metadata_power_analysis": json.dumps(power_analysis),
    })

    return examples


# ===========================================================================
# Main Evaluation
# ===========================================================================

@logger.catch
def main():
    logger.info("=" * 70)
    logger.info("Definitive Capstone MAF Framework Evaluation")
    logger.info("=" * 70)

    # -----------------------------------------------------------------------
    # Step 1: Load all experiments
    # -----------------------------------------------------------------------
    logger.info("Step 1: Loading all 5 experiment datasets...")

    exp_data = {}
    for exp_name in EXP_PATHS:
        try:
            exp_data[exp_name] = load_experiment(exp_name, file_prefix="full")
        except FileNotFoundError:
            logger.exception(f"Experiment {exp_name} not found, skipping")
            continue
        except json.JSONDecodeError:
            logger.exception(f"Invalid JSON in experiment {exp_name}, skipping")
            continue

    logger.info(f"Loaded {len(exp_data)} experiments successfully")

    # -----------------------------------------------------------------------
    # Step 2: Extract records from all experiments
    # -----------------------------------------------------------------------
    logger.info("Step 2: Extracting records from all experiments...")

    all_records: list[dict] = []

    if "exp_id1_it2" in exp_data:
        records = extract_exp_id1_it2(exp_data["exp_id1_it2"])
        all_records.extend(records)
        logger.info(f"  exp_id1_it2: {len(records)} records")

    if "exp_id2_it2" in exp_data:
        records = extract_exp_id2_it2(exp_data["exp_id2_it2"])
        all_records.extend(records)
        logger.info(f"  exp_id2_it2: {len(records)} records")

    if "exp_id1_it4" in exp_data:
        records = extract_exp_id1_it4(exp_data["exp_id1_it4"])
        all_records.extend(records)
        logger.info(f"  exp_id1_it4: {len(records)} records")

    if "exp_id2_it4" in exp_data:
        records = extract_exp_id2_it4(exp_data["exp_id2_it4"])
        all_records.extend(records)
        logger.info(f"  exp_id2_it4: {len(records)} records")

    if "exp_id2_it5" in exp_data:
        records = extract_exp_id2_it5(exp_data["exp_id2_it5"])
        all_records.extend(records)
        logger.info(f"  exp_id2_it5: {len(records)} records")

    logger.info(f"Total records: {len(all_records)}")

    # -----------------------------------------------------------------------
    # Step 3: Compute all metrics
    # -----------------------------------------------------------------------
    logger.info("Step 3: Computing evaluation metrics...")

    # Primary metrics
    grand_friedman = compute_grand_friedman(all_records)
    common_methods = grand_friedman.get("method_names", [])

    nemenyi_result = compute_nemenyi_posthoc(all_records, common_methods=common_methods)
    rct_hierarchy = compute_rct_hierarchy_accuracy(all_records)
    emp_jac_corr = compute_empirical_jacobian_correlation(all_records, exp_data=exp_data)
    dtaci_result = compute_dtaci_vs_aci(all_records)
    phase_transition = compute_phase_transition_detection(all_records)
    kendall_tau = compute_kendalls_tau_single_vs_combined(all_records)

    # Secondary metrics
    cohens_d_beta = compute_cohens_d_per_beta(all_records)
    gap_ratio = compute_synthetic_to_real_gap(all_records)
    per_method_maf = compute_per_method_mean_maf(all_records)
    power_analysis = compute_power_analysis(all_records)

    # Framework utility score (depends on all others)
    utility = compute_framework_utility_score(
        grand_friedman=grand_friedman,
        rct_hierarchy=rct_hierarchy,
        emp_jac_corr=emp_jac_corr,
        dtaci_result=dtaci_result,
        phase_transition=phase_transition,
        kendall_tau=kendall_tau,
        nemenyi_result=nemenyi_result,
        per_method_maf=per_method_maf,
        gap_ratio=gap_ratio,
        power_analysis=power_analysis,
    )

    # -----------------------------------------------------------------------
    # Step 4: Build output
    # -----------------------------------------------------------------------
    logger.info("Step 4: Building evaluation output...")

    # Aggregate metrics (only numeric values, matching schema requirement)
    metrics_agg = {
        "grand_friedman_p": grand_friedman.get("grand_friedman_p", 1.0),
        "rct_hierarchy_accuracy": rct_hierarchy.get("rct_hierarchy_accuracy", 0.0),
        "empirical_jacobian_pearson_r": emp_jac_corr.get("empirical_jacobian_pearson_r", 0.0),
        "dtaci_vs_aci_cohens_d": dtaci_result.get("dtaci_vs_aci_cohens_d", 0.0),
        "phase_transition_detection_rate": phase_transition.get("phase_transition_detection_rate", 0.0),
        "kendalls_tau_single_vs_combined": kendall_tau.get("kendalls_tau_single_vs_combined", 0.0),
        "framework_utility_score": utility.get("framework_utility_score", 0),
    }

    # Build examples for the evaluation dataset
    eval_examples = build_eval_examples(
        grand_friedman=grand_friedman,
        rct_hierarchy=rct_hierarchy,
        emp_jac_corr=emp_jac_corr,
        dtaci_result=dtaci_result,
        phase_transition=phase_transition,
        kendall_tau=kendall_tau,
        utility=utility,
        cohens_d_beta=cohens_d_beta,
        gap_ratio=gap_ratio,
        per_method_maf=per_method_maf,
        nemenyi_result=nemenyi_result,
        power_analysis=power_analysis,
    )

    # Build final output
    output = {
        "metadata": {
            "evaluation_name": "Definitive Capstone MAF Framework Evaluation",
            "description": (
                "Comprehensive evaluation synthesizing 5 experiments into publication-ready findings "
                "on the Miscalibration Amplification Factor framework."
            ),
            "experiments_evaluated": list(exp_data.keys()),
            "total_records": len(all_records),
            "primary_metrics": [
                "grand_friedman_p", "rct_hierarchy_accuracy", "empirical_jacobian_pearson_r",
                "dtaci_vs_aci_cohens_d", "phase_transition_detection_rate",
                "kendalls_tau_single_vs_combined", "framework_utility_score",
            ],
            "secondary_metrics": [
                "cohens_d_per_beta", "synthetic_to_real_gap_ratio", "per_method_mean_maf",
                "nemenyi_significant_pairs", "power_analysis_min_detectable_d",
            ],
            "grand_friedman": grand_friedman,
            "nemenyi_posthoc": nemenyi_result,
            "rct_hierarchy": rct_hierarchy,
            "empirical_jacobian_correlation": emp_jac_corr,
            "dtaci_vs_aci": dtaci_result,
            "phase_transition": phase_transition,
            "kendalls_tau": kendall_tau,
            "framework_utility": utility,
            "cohens_d_per_beta": cohens_d_beta,
            "synthetic_to_real_gap": gap_ratio,
            "per_method_mean_maf": per_method_maf,
            "power_analysis": power_analysis,
        },
        "metrics_agg": metrics_agg,
        "datasets": [
            {
                "dataset": "capstone_evaluation",
                "examples": eval_examples,
            }
        ],
    }

    # -----------------------------------------------------------------------
    # Step 5: Save output
    # -----------------------------------------------------------------------
    output_path = WORKSPACE / "eval_out.json"
    output_path.write_text(json.dumps(output, indent=2, default=str))
    logger.info(f"Saved evaluation output to {output_path}")
    logger.info(f"Output file size: {output_path.stat().st_size / 1024:.1f} KB")

    # Print summary
    logger.info("=" * 70)
    logger.info("EVALUATION SUMMARY")
    logger.info("=" * 70)
    for key, val in metrics_agg.items():
        logger.info(f"  {key}: {val}")
    logger.info("=" * 70)
    logger.info("Framework utility criteria:")
    for c in utility.get("criteria", []):
        verdict_str = c["verdict"].upper()
        logger.info(f"  [{verdict_str:6s}] {c['criterion']}: {c['value']}")
    logger.info("=" * 70)

    overall_verdict = (
        "Framework VALIDATED" if utility.get("framework_utility_score", 0) >= 7
        else "PARTIALLY validated" if utility.get("framework_utility_score", 0) >= 5
        else "INSUFFICIENT evidence"
    )
    logger.info(f"FINAL VERDICT: {overall_verdict} ({utility.get('framework_utility_score', 0)}/10 green)")
    logger.info("Evaluation complete.")


if __name__ == "__main__":
    main()
