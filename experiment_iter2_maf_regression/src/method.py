#!/usr/bin/env python3
"""MAF Regression Experiment: Feedback Loop Calibration Stability for 4 Uncertainty Methods.

Runs a 50-round feedback loop simulation at 3 feedback strengths (0.1, 0.3, 0.6)
for 4 uncertainty methods, computing calibration error trajectories, empirical MAF
ratios, and Jacobian-based spectral MAF to test whether the Miscalibration
Amplification Factor predicts calibration stability in regression prediction intervals.

Methods:
  1. Ensemble Disagreement (10 bootstrap GBR models, mean ± z*std)
  2. Conformal ACI (Split conformal + Adaptive Conformal Inference)
  3. Quantile Regression (GBR with quantile loss at tau=0.05, 0.95)
  4. Heteroscedastic Bootstrap (10 bootstrap GBR, percentile intervals)

Baseline:
  - Naive baseline: assumes all methods degrade equally (no MAF prediction)

Output: method_out.json following exp_gen_sol_out schema.
"""

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
from loguru import logger
from sklearn.ensemble import GradientBoostingRegressor

# ─── Logging Setup ───────────────────────────────────────────────────────────
logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
WORKSPACE = Path(__file__).resolve().parent
LOG_DIR = WORKSPACE / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
logger.add(str(LOG_DIR / "run.log"), rotation="30 MB", level="DEBUG")

# ─── Resource Limits ─────────────────────────────────────────────────────────
# 14 GB RAM limit (system has 16 GB), 3600s CPU time
try:
    resource.setrlimit(resource.RLIMIT_AS, (14 * 1024**3, 14 * 1024**3))
    resource.setrlimit(resource.RLIMIT_CPU, (3600, 3600))
except (ValueError, resource.error) as e:
    logger.warning(f"Could not set resource limits: {e}")

# ─── CLI Arguments ───────────────────────────────────────────────────────────
_parser = argparse.ArgumentParser(description="MAF Regression Experiment")
_parser.add_argument("--input", type=str, default=None, help="Input JSON file path")
_parser.add_argument("--output", type=str, default=None, help="Output JSON file path")
_parser.add_argument("--max-examples", type=int, default=0, help="Max examples per split (0=all)")
_parser.add_argument("--n-rounds", type=int, default=50, help="Number of feedback rounds")
_parser.add_argument("--n-ensemble", type=int, default=10, help="Number of ensemble members")
_parser.add_argument("--jacobian-rounds", type=str, default="5,15,25,35,45", help="Comma-separated rounds for Jacobian MAF")
_parser.add_argument("--jacobian-k", type=int, default=10, help="Jacobian replicates")
_args = _parser.parse_args()

# ─── Configuration ───────────────────────────────────────────────────────────
INPUT_FILE = Path(_args.input) if _args.input else WORKSPACE / "full_data_out.json"
OUTPUT_FILE = Path(_args.output) if _args.output else WORKSPACE / "method_out.json"
MAX_EXAMPLES = _args.max_examples
RANDOM_SEED = 42
N_ROUNDS = _args.n_rounds
NOMINAL_COVERAGE = 0.90
ACI_GAMMA = 0.005
N_ENSEMBLE = _args.n_ensemble
N_BINS = 10
JACOBIAN_PERTURBATION_H = 0.02
JACOBIAN_K_REPLICATES = _args.jacobian_k
JACOBIAN_ROUNDS = [int(x) for x in _args.jacobian_rounds.split(",")]
SMOOTHING_WINDOW = 3
GBR_PARAMS = {"n_estimators": 100, "max_depth": 5, "random_state": RANDOM_SEED}


# =============================================================================
# STEP 0: LOAD DATA
# =============================================================================
def load_and_parse_data(filepath: Path) -> dict:
    """Load exp_sel_data_out.json and parse examples into numpy arrays.

    Args:
        filepath: Path to JSON data file.

    Returns:
        Dict mapping dataset name -> {X_train, y_train, X_cal, y_cal, X_test,
        y_test, feedback_strength}.
    """
    logger.info(f"Loading data from {filepath}")
    raw = json.loads(filepath.read_text())

    datasets = {}
    for ds_entry in raw["datasets"]:
        ds_name = ds_entry["dataset"]
        examples = ds_entry["examples"]

        X_list: list[list[float]] = []
        y_list: list[float] = []
        folds: list[str] = []

        for ex in examples:
            # Input: JSON string of feature list
            try:
                x_parsed = json.loads(ex["input"])
            except (json.JSONDecodeError, TypeError):
                x_parsed = [float(v) for v in ex["input"].split(",")]

            if isinstance(x_parsed, dict):
                x_parsed = list(x_parsed.values())

            # Output: string representation of float
            y_val = ex["output"]
            if isinstance(y_val, str):
                y_val = float(y_val)

            X_list.append(x_parsed)
            y_list.append(float(y_val))
            folds.append(ex.get("metadata_fold", "train"))

        X = np.array(X_list, dtype=np.float64)
        y = np.array(y_list, dtype=np.float64)

        # Extract feedback_strength from metadata or dataset name
        fb_str = examples[0].get("metadata_feedback_strength", None)
        if fb_str is None:
            fb_str = float(ds_name.split("_")[-1])

        # Split by fold
        train_mask = np.array([f == "train" for f in folds])
        cal_mask = np.array([f == "cal" for f in folds])
        test_mask = np.array([f == "test" for f in folds])

        datasets[ds_name] = {
            "X_train": X[train_mask],
            "y_train": y[train_mask],
            "X_cal": X[cal_mask],
            "y_cal": y[cal_mask],
            "X_test": X[test_mask],
            "y_test": y[test_mask],
            "feedback_strength": float(fb_str),
        }

        logger.info(
            f"  {ds_name}: train={train_mask.sum()}, cal={cal_mask.sum()}, "
            f"test={test_mask.sum()}, fb={fb_str}"
        )

    return datasets


# =============================================================================
# STEP 1: FEEDBACK ENGINE
# =============================================================================
def apply_feedback(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    feedback_strength: float,
) -> np.ndarray:
    """Self-fulfilling prophecy feedback: shift targets toward predictions.

    For above-median predictions, shift target toward prediction:
      y_new = y + feedback_strength * (y_hat - y)

    Args:
        y_true: Current target values.
        y_pred: Model predictions.
        feedback_strength: Strength of the feedback shift (0 to 1).

    Returns:
        Updated target values.
    """
    y_new = y_true.copy()
    median_pred = np.median(y_pred)
    above_mask = y_pred > median_pred
    y_new[above_mask] = (
        y_true[above_mask]
        + feedback_strength * (y_pred[above_mask] - y_true[above_mask])
    )
    return y_new


# =============================================================================
# STEP 2: FOUR UNCERTAINTY METHODS
# =============================================================================
class EnsembleDisagreement:
    """10 bootstrap-resampled GBR models; interval = mean ± z*std (90% nominal)."""

    name = "ensemble_disagreement"

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_cal: np.ndarray | None = None,
        y_cal: np.ndarray | None = None,
    ) -> None:
        self.models = []
        rng = np.random.RandomState(RANDOM_SEED)
        for _ in range(N_ENSEMBLE):
            idx = rng.choice(len(X_train), size=len(X_train), replace=True)
            model = GradientBoostingRegressor(**GBR_PARAMS)
            model.fit(X_train[idx], y_train[idx])
            self.models.append(model)

    def predict_interval(
        self, X: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        preds = np.array([m.predict(X) for m in self.models])
        mean_pred = preds.mean(axis=0)
        std_pred = preds.std(axis=0)
        z = 1.6449  # z for 90% two-sided
        return mean_pred - z * std_pred, mean_pred + z * std_pred, mean_pred


class ConformalACI:
    """Split-conformal with Adaptive Conformal Inference (ACI).

    Nonconformity score: |y - y_hat|
    Initial quantile: 90th percentile of calibration scores
    ACI update: alpha_{t+1} = alpha_t + gamma * (alpha_target - err_t)
    """

    name = "conformal_aci"

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_cal: np.ndarray | None = None,
        y_cal: np.ndarray | None = None,
    ) -> None:
        self.base_model = GradientBoostingRegressor(**GBR_PARAMS)
        self.base_model.fit(X_train, y_train)

        if X_cal is not None and y_cal is not None and len(X_cal) > 0:
            cal_preds = self.base_model.predict(X_cal)
            self.scores = np.abs(y_cal - cal_preds)
        else:
            # Fallback: use training residuals
            train_preds = self.base_model.predict(X_train)
            self.scores = np.abs(y_train - train_preds)

        self.alpha = 1 - NOMINAL_COVERAGE  # 0.10
        self.quantile_value = float(np.quantile(self.scores, NOMINAL_COVERAGE))

    def predict_interval(
        self, X: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        point_pred = self.base_model.predict(X)
        lower = point_pred - self.quantile_value
        upper = point_pred + self.quantile_value
        return lower, upper, point_pred

    def update_alpha(self, coverage_error: float) -> None:
        """ACI update rule: alpha_{t+1} = alpha_t + gamma*(alpha_target - err_t)."""
        self.alpha = self.alpha + ACI_GAMMA * (0.10 - coverage_error)
        self.alpha = float(np.clip(self.alpha, 0.01, 0.50))
        self.quantile_value = float(np.quantile(self.scores, 1.0 - self.alpha))


class QuantileRegression:
    """GBR with quantile loss at tau=0.05 and tau=0.95 for 90% PI."""

    name = "quantile_regression"

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_cal: np.ndarray | None = None,
        y_cal: np.ndarray | None = None,
    ) -> None:
        params = {k: v for k, v in GBR_PARAMS.items()}
        params["loss"] = "quantile"

        params["alpha"] = 0.05
        self.model_lower = GradientBoostingRegressor(**params)
        self.model_lower.fit(X_train, y_train)

        params["alpha"] = 0.95
        self.model_upper = GradientBoostingRegressor(**params)
        self.model_upper.fit(X_train, y_train)

        params["alpha"] = 0.50
        self.model_median = GradientBoostingRegressor(**params)
        self.model_median.fit(X_train, y_train)

    def predict_interval(
        self, X: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lower = self.model_lower.predict(X)
        upper = self.model_upper.predict(X)
        point = self.model_median.predict(X)
        # Handle quantile crossing
        lower_final = np.minimum(lower, upper)
        upper_final = np.maximum(lower, upper)
        return lower_final, upper_final, point


class HeteroscedasticBootstrap:
    """10 bootstrap GBR models; interval = percentile method (5th, 95th)."""

    name = "heteroscedastic_bootstrap"

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_cal: np.ndarray | None = None,
        y_cal: np.ndarray | None = None,
    ) -> None:
        self.models = []
        rng = np.random.RandomState(RANDOM_SEED + 100)
        for _ in range(N_ENSEMBLE):
            idx = rng.choice(len(X_train), size=len(X_train), replace=True)
            model = GradientBoostingRegressor(**GBR_PARAMS)
            model.fit(X_train[idx], y_train[idx])
            self.models.append(model)

    def predict_interval(
        self, X: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        preds = np.array([m.predict(X) for m in self.models])
        lower = np.percentile(preds, 5, axis=0)
        upper = np.percentile(preds, 95, axis=0)
        point = np.median(preds, axis=0)
        return lower, upper, point


# =============================================================================
# STEP 3: CALIBRATION METRICS
# =============================================================================
def compute_calibration_metrics(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    point_pred: np.ndarray,
    n_bins: int = N_BINS,
) -> dict:
    """Compute calibration metrics for regression prediction intervals.

    Args:
        y_true: Ground truth targets.
        lower: Lower bounds of prediction intervals.
        upper: Upper bounds of prediction intervals.
        point_pred: Point predictions.
        n_bins: Number of bins for binned calibration.

    Returns:
        Dict with coverage, avg_width, coverage_deviation, bin_coverage_deviations,
        scalar_cal_error.
    """
    inside = (y_true >= lower) & (y_true <= upper)
    coverage = float(inside.mean())
    avg_width = float((upper - lower).mean())
    coverage_deviation = abs(coverage - NOMINAL_COVERAGE)

    # 10-bin calibration vector (bin by predicted value)
    # Use percentile-based bins for equal-mass binning
    bin_edges = np.percentile(point_pred, np.linspace(0, 100, n_bins + 1))
    # Ensure unique edges by adding small perturbations
    for i in range(1, len(bin_edges)):
        if bin_edges[i] <= bin_edges[i - 1]:
            bin_edges[i] = bin_edges[i - 1] + 1e-10
    bin_edges[-1] += 1e-10  # ensure last bin includes max

    bin_deviations = np.zeros(n_bins)
    for b in range(n_bins):
        mask = (point_pred >= bin_edges[b]) & (point_pred < bin_edges[b + 1])
        if mask.sum() > 0:
            bin_cov = inside[mask].mean()
            bin_deviations[b] = abs(bin_cov - NOMINAL_COVERAGE)
        else:
            bin_deviations[b] = 0.0

    scalar_cal_error = float(bin_deviations.mean())

    return {
        "coverage": coverage,
        "avg_width": avg_width,
        "coverage_deviation": coverage_deviation,
        "bin_coverage_deviations": bin_deviations.tolist(),
        "scalar_cal_error": scalar_cal_error,
    }


# =============================================================================
# STEP 4: EMPIRICAL MAF COMPUTATION
# =============================================================================
def compute_empirical_maf(
    cal_errors: list[float], window: int = SMOOTHING_WINDOW
) -> list[float]:
    """Compute empirical MAF as smoothed ratio of consecutive calibration errors.

    MAF_t = cal_error[t+1] / cal_error[t], with moving average smoothing.

    Args:
        cal_errors: List of scalar calibration errors per round.
        window: Smoothing window size.

    Returns:
        List of MAF values (length = len(cal_errors) - 1).
    """
    maf_raw: list[float] = []
    for t in range(len(cal_errors) - 1):
        if cal_errors[t] > 1e-10:
            maf_raw.append(cal_errors[t + 1] / cal_errors[t])
        else:
            maf_raw.append(1.0)

    # Smooth with moving average
    maf_smoothed: list[float] = []
    for i in range(len(maf_raw)):
        start = max(0, i - window + 1)
        maf_smoothed.append(float(np.mean(maf_raw[start : i + 1])))

    return maf_smoothed


# =============================================================================
# STEP 5: JACOBIAN MAF (SPECTRAL RADIUS) — at selected rounds
# =============================================================================
JACOBIAN_MAX_TRAIN = 300  # Subsample training data for Jacobian speed
JACOBIAN_GBR_PARAMS = {"n_estimators": 50, "max_depth": 4, "random_state": RANDOM_SEED}


def _make_fast_method(method_class: type):
    """Create a fast variant of a method class for Jacobian estimation.

    Uses fewer estimators and smaller trees.
    """
    class FastMethod(method_class):
        pass

    # Patch GBR params for speed
    original_fit = method_class.fit

    def fast_fit(self, X_train, y_train, X_cal=None, y_cal=None):
        # Temporarily override GBR_PARAMS
        saved = dict(GBR_PARAMS)
        GBR_PARAMS.update(JACOBIAN_GBR_PARAMS)
        try:
            original_fit(self, X_train, y_train, X_cal, y_cal)
        finally:
            GBR_PARAMS.update(saved)

    FastMethod.fit = fast_fit
    FastMethod.name = method_class.name
    return FastMethod


def compute_jacobian_maf(
    X_train: np.ndarray,
    y_train_current: np.ndarray,
    X_cal: np.ndarray,
    y_cal_current: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    method_class: type,
    feedback_strength: float,
    base_bin_deviations: np.ndarray,
    h: float = JACOBIAN_PERTURBATION_H,
    K: int = JACOBIAN_K_REPLICATES,
    n_bins: int = N_BINS,
) -> tuple[float, list[list[float]], list[float]]:
    """Estimate Jacobian of calibration-error-propagation map via finite differences.

    Uses subsampled training data and reduced GBR complexity for speed.
    Total model fits: 1 (base) + n_bins * K (perturbed) per method call.

    Args:
        X_train: Training features.
        y_train_current: Current (feedback-corrupted) training targets.
        X_cal: Calibration features.
        y_cal_current: Current calibration targets.
        X_test: Test features.
        y_test: Original test targets (ground truth).
        method_class: Uncertainty method class to instantiate.
        feedback_strength: Feedback strength parameter.
        base_bin_deviations: Current bin coverage deviation vector.
        h: Perturbation step size.
        K: Number of replicates for variance reduction.
        n_bins: Number of bins.

    Returns:
        (spectral_radius, jacobian_matrix, eigenvalues)
    """
    # Subsample training data for speed
    rng_sub = np.random.RandomState(RANDOM_SEED + 999)
    n_train = len(X_train)
    if n_train > JACOBIAN_MAX_TRAIN:
        idx_sub = rng_sub.choice(n_train, size=JACOBIAN_MAX_TRAIN, replace=False)
        X_tr_jac = X_train[idx_sub]
        y_tr_jac = y_train_current[idx_sub]
    else:
        X_tr_jac = X_train
        y_tr_jac = y_train_current

    # Use faster GBR params for Jacobian estimation
    saved_params = dict(GBR_PARAMS)
    GBR_PARAMS.update(JACOBIAN_GBR_PARAMS)

    try:
        # Base: run one feedback round and get e_{t+1} without perturbation
        method_base = method_class()
        method_base.fit(X_tr_jac, y_tr_jac, X_cal, y_cal_current)
        lower_b, upper_b, pred_b = method_base.predict_interval(X_test)
        base_metrics = compute_calibration_metrics(y_test, lower_b, upper_b, pred_b)
        e_base = np.array(base_metrics["bin_coverage_deviations"])

        # Build Jacobian column by column
        J = np.zeros((n_bins, n_bins))

        # Precompute bin edges from base predictions on test set
        bin_edges = np.percentile(pred_b, np.linspace(0, 100, n_bins + 1))
        for i in range(1, len(bin_edges)):
            if bin_edges[i] <= bin_edges[i - 1]:
                bin_edges[i] = bin_edges[i - 1] + 1e-10
        bin_edges[-1] += 1e-10

        # Get training predictions for binning (reuse base model)
        _, _, train_pred = method_base.predict_interval(X_tr_jac)

        for d in range(n_bins):
            if d < n_bins - 1:
                bin_mask = (train_pred >= bin_edges[d]) & (
                    train_pred < bin_edges[d + 1]
                )
            else:
                bin_mask = train_pred >= bin_edges[d]

            perturbed_results: list[np.ndarray] = []
            for k_rep in range(K):
                rng = np.random.RandomState(RANDOM_SEED + d * 100 + k_rep)

                y_tr_perturbed = y_tr_jac.copy()
                if bin_mask.sum() > 0:
                    noise_scale = h * np.std(y_tr_jac[bin_mask])
                    if noise_scale < 1e-10:
                        noise_scale = h * np.std(y_tr_jac)
                    y_tr_perturbed[bin_mask] += rng.normal(
                        0, noise_scale, bin_mask.sum()
                    )

                # Retrain and evaluate
                method_pert = method_class()
                method_pert.fit(X_tr_jac, y_tr_perturbed, X_cal, y_cal_current)
                lower_p, upper_p, pred_p = method_pert.predict_interval(X_test)
                pert_metrics = compute_calibration_metrics(
                    y_test, lower_p, upper_p, pred_p
                )
                perturbed_results.append(
                    np.array(pert_metrics["bin_coverage_deviations"])
                )

            # Average over K replicates
            e_perturbed = np.mean(perturbed_results, axis=0)

            # Finite difference: J[:, d] = (e_perturbed - e_base) / h
            J[:, d] = (e_perturbed - e_base) / h

    finally:
        # Restore original GBR params
        GBR_PARAMS.update(saved_params)

    # Spectral radius
    eigenvalues = np.linalg.eigvals(J)
    spectral_radius = float(np.max(np.abs(eigenvalues)))

    # Return only real parts for JSON serialization
    eig_real = [float(np.real(e)) for e in eigenvalues]

    return spectral_radius, J.tolist(), eig_real


# =============================================================================
# STEP 6: MAIN FEEDBACK LOOP SIMULATION
# =============================================================================
def run_experiment_for_dataset(ds_name: str, ds_data: dict) -> dict:
    """Run N_ROUNDS-round feedback loop for one dataset (one feedback strength).

    Args:
        ds_name: Dataset name.
        ds_data: Dict with X_train, y_train, X_cal, y_cal, X_test, y_test,
                 feedback_strength.

    Returns:
        Dict mapping method name -> trajectory data.
    """
    fb_strength = ds_data["feedback_strength"]
    X_train = ds_data["X_train"].copy()
    y_train = ds_data["y_train"].copy()
    X_cal = ds_data["X_cal"].copy()
    y_cal = ds_data["y_cal"].copy()
    X_test = ds_data["X_test"].copy()
    y_test_orig = ds_data["y_test"].copy()

    methods = [
        EnsembleDisagreement,
        ConformalACI,
        QuantileRegression,
        HeteroscedasticBootstrap,
    ]
    rng = np.random.RandomState(RANDOM_SEED)

    # Storage: per-method trajectories
    results: dict[str, dict] = {}
    for M in methods:
        results[M.name] = {
            "calibration_trajectory": [],
            "coverage_trajectory": [],
            "width_trajectory": [],
            "cal_error_trajectory": [],
            "empirical_maf": [],
            "jacobian_maf": {},
        }

    # Mutable targets (evolve via feedback)
    y_train_cur = y_train.copy()
    y_cal_cur = y_cal.copy()
    y_test_cur = y_test_orig.copy()

    # ACI state persists across rounds
    aci_instance: ConformalACI | None = None

    for round_t in range(N_ROUNDS):
        round_start = time.time()
        if round_t % 10 == 0 or round_t == N_ROUNDS - 1:
            logger.info(
                f"  Round {round_t}/{N_ROUNDS} for {ds_name} (fb={fb_strength})"
            )

        for M_cls in methods:
            m_name = M_cls.name

            method = M_cls()
            method.fit(X_train, y_train_cur, X_cal, y_cal_cur)

            # For ACI: carry over alpha state from previous round
            if m_name == "conformal_aci" and aci_instance is not None:
                method.alpha = aci_instance.alpha
                method.quantile_value = float(
                    np.quantile(method.scores, 1.0 - method.alpha)
                )

            lower, upper, point_pred = method.predict_interval(X_test)

            # Measure calibration against ORIGINAL y_test (ground truth)
            cal_metrics = compute_calibration_metrics(
                y_test_orig, lower, upper, point_pred
            )

            results[m_name]["calibration_trajectory"].append(cal_metrics)
            results[m_name]["coverage_trajectory"].append(cal_metrics["coverage"])
            results[m_name]["width_trajectory"].append(cal_metrics["avg_width"])
            results[m_name]["cal_error_trajectory"].append(
                cal_metrics["scalar_cal_error"]
            )

            # ACI-specific update
            if m_name == "conformal_aci":
                err_t = 1.0 - cal_metrics["coverage"]
                method.update_alpha(err_t)
                aci_instance = method  # persist state

            # Jacobian MAF at designated rounds
            if round_t in JACOBIAN_ROUNDS:
                try:
                    sr, jac, eigs = compute_jacobian_maf(
                        X_train=X_train,
                        y_train_current=y_train_cur,
                        X_cal=X_cal,
                        y_cal_current=y_cal_cur,
                        X_test=X_test,
                        y_test=y_test_orig,
                        method_class=M_cls,
                        feedback_strength=fb_strength,
                        base_bin_deviations=np.array(
                            cal_metrics["bin_coverage_deviations"]
                        ),
                    )
                    results[m_name]["jacobian_maf"][str(round_t)] = {
                        "spectral_radius": sr,
                        "jacobian": jac,
                        "eigenvalues": eigs,
                    }
                    logger.debug(
                        f"    Jacobian MAF: {m_name} round {round_t} -> SR={sr:.4f}"
                    )
                except Exception:
                    logger.exception(
                        f"Jacobian MAF failed at round {round_t} for {m_name}"
                    )
                    results[m_name]["jacobian_maf"][str(round_t)] = {
                        "spectral_radius": None,
                        "error": "computation_failed",
                    }

        # Apply feedback to ALL targets for next round
        base_model = GradientBoostingRegressor(**GBR_PARAMS)
        base_model.fit(X_train, y_train_cur)

        y_pred_train = base_model.predict(X_train)
        y_pred_cal = base_model.predict(X_cal)
        y_pred_test = base_model.predict(X_test)

        y_train_cur = apply_feedback(y_train_cur, y_pred_train, fb_strength)
        y_cal_cur = apply_feedback(y_cal_cur, y_pred_cal, fb_strength)
        y_test_cur = apply_feedback(y_test_cur, y_pred_test, fb_strength)

        round_elapsed = time.time() - round_start
        if round_t % 10 == 0:
            logger.debug(f"    Round {round_t} took {round_elapsed:.1f}s")

    # Compute empirical MAF for each method
    for m_name in results:
        cal_errors = results[m_name]["cal_error_trajectory"]
        results[m_name]["empirical_maf"] = compute_empirical_maf(cal_errors)

    return results


# =============================================================================
# STEP 7: ANALYSIS & HYPOTHESIS TESTING
# =============================================================================
def analyze_results(all_results: dict) -> dict:
    """Analyze results across all datasets/methods to test 3 MAF predictions.

    Prediction (a): Conformal ACI has MAF < 1 under mild feedback (fb=0.1, 0.3)
    Prediction (b): Ensemble disagreement crosses MAF=1 threshold earliest
    Prediction (c): Empirical MAF correlates with Jacobian MAF (Pearson r > 0.8)

    Args:
        all_results: Dict mapping dataset name -> method name -> trajectory data.

    Returns:
        Analysis summary dict.
    """
    analysis: dict = {
        "prediction_a_conformal_stable": {},
        "prediction_b_ensemble_worst": {},
        "prediction_c_maf_correlation": {},
        "method_rankings": {},
        "phase_transition_analysis": {},
    }

    for ds_name, ds_results in all_results.items():
        # Method ranking by average empirical MAF (last 20 rounds)
        avg_mafs: dict[str, float | None] = {}
        for m_name, m_data in ds_results.items():
            emaf = m_data["empirical_maf"]
            if len(emaf) >= 20:
                avg_mafs[m_name] = float(np.mean(emaf[-20:]))
            elif emaf:
                avg_mafs[m_name] = float(np.mean(emaf))
            else:
                avg_mafs[m_name] = None

        ranking = sorted(
            avg_mafs.items(), key=lambda x: x[1] if x[1] is not None else 999
        )
        analysis["method_rankings"][ds_name] = {
            "ranking": [[m, v] for m, v in ranking],
            "avg_mafs": avg_mafs,
        }

        # Prediction (a): Is conformal's avg MAF < 1?
        conf_maf = avg_mafs.get("conformal_aci", None)
        analysis["prediction_a_conformal_stable"][ds_name] = {
            "conformal_avg_maf": conf_maf,
            "is_stable": conf_maf < 1.0 if conf_maf is not None else None,
        }

        # Prediction (b): Does ensemble have highest avg MAF?
        if ranking:
            worst_method = ranking[-1][0]
            analysis["prediction_b_ensemble_worst"][ds_name] = {
                "worst_method": worst_method,
                "ensemble_is_worst": worst_method == "ensemble_disagreement",
                "ensemble_avg_maf": avg_mafs.get("ensemble_disagreement", None),
            }

        # Prediction (c): Correlation between empirical and Jacobian MAF
        emp_vals: list[float] = []
        jac_vals: list[float] = []
        for m_name, m_data in ds_results.items():
            for rnd_str, jac_data in m_data.get("jacobian_maf", {}).items():
                rnd = int(rnd_str)
                sr = jac_data.get("spectral_radius")
                if sr is not None and rnd < len(m_data["empirical_maf"]):
                    emp_vals.append(m_data["empirical_maf"][rnd])
                    jac_vals.append(sr)

        if len(emp_vals) >= 3:
            corr = float(np.corrcoef(emp_vals, jac_vals)[0, 1])
            if np.isnan(corr):
                corr = 0.0
            analysis["prediction_c_maf_correlation"][ds_name] = {
                "pearson_r": corr,
                "n_points": len(emp_vals),
                "exceeds_threshold": abs(corr) > 0.8,
            }
        else:
            analysis["prediction_c_maf_correlation"][ds_name] = {
                "pearson_r": None,
                "n_points": len(emp_vals),
                "exceeds_threshold": None,
                "note": "insufficient_data_points",
            }

        # Phase transition analysis: find round where MAF first exceeds 1
        phase: dict = {}
        for m_name, m_data in ds_results.items():
            emaf = m_data["empirical_maf"]
            first_above_1: int | None = None
            for i, v in enumerate(emaf):
                if v > 1.0:
                    first_above_1 = i + 1
                    break

            cal_traj = m_data["cal_error_trajectory"]
            phase[m_name] = {
                "first_round_maf_above_1": first_above_1,
                "final_cal_error": cal_traj[-1] if cal_traj else None,
                "initial_cal_error": cal_traj[0] if cal_traj else None,
                "cal_error_ratio": (
                    cal_traj[-1] / cal_traj[0]
                    if cal_traj and cal_traj[0] > 1e-10
                    else None
                ),
            }
        analysis["phase_transition_analysis"][ds_name] = phase

    return analysis


# =============================================================================
# STEP 8: FORMAT OUTPUT (exp_gen_sol_out schema)
# =============================================================================
def format_output(
    all_results: dict,
    analysis: dict,
    datasets_meta: dict,
) -> dict:
    """Format into exp_gen_sol_out.json schema.

    Each "example" = one (method x feedback_strength x round) observation.

    Args:
        all_results: Full experiment results.
        analysis: Analysis summary.
        datasets_meta: Metadata per dataset.

    Returns:
        Schema-compliant output dict.
    """
    output: dict = {
        "metadata": {
            "experiment": "MAF_regression",
            "n_rounds": N_ROUNDS,
            "nominal_coverage": NOMINAL_COVERAGE,
            "n_ensemble": N_ENSEMBLE,
            "gbr_params": GBR_PARAMS,
            "aci_gamma": ACI_GAMMA,
            "jacobian_perturbation_h": JACOBIAN_PERTURBATION_H,
            "jacobian_k_replicates": JACOBIAN_K_REPLICATES,
            "jacobian_rounds": JACOBIAN_ROUNDS,
        },
        "datasets": [],
    }

    for ds_name, ds_results in all_results.items():
        fb_str = datasets_meta[ds_name]["feedback_strength"]
        examples: list[dict] = []

        for m_name, m_data in ds_results.items():
            for round_t in range(N_ROUNDS):
                cal = m_data["calibration_trajectory"][round_t]

                input_dict = {
                    "method": m_name,
                    "feedback_strength": fb_str,
                    "round": round_t,
                    "nominal_coverage": NOMINAL_COVERAGE,
                }

                output_dict = {
                    "coverage": cal["coverage"],
                    "avg_width": cal["avg_width"],
                    "scalar_cal_error": cal["scalar_cal_error"],
                    "coverage_deviation": cal["coverage_deviation"],
                }

                # predict_maf_framework: MAF-based prediction
                emaf_val = (
                    m_data["empirical_maf"][round_t]
                    if round_t < len(m_data["empirical_maf"])
                    else None
                )
                jac_maf = (
                    m_data["jacobian_maf"]
                    .get(str(round_t), {})
                    .get("spectral_radius", None)
                )
                predict_maf = {
                    "empirical_maf": emaf_val,
                    "jacobian_maf": jac_maf,
                    "predicted_stability": (
                        "stable" if (emaf_val is not None and emaf_val < 1.0) else "unstable"
                    ),
                }

                # predict_baseline: naive assumption all methods degrade equally
                predict_baseline = {
                    "predicted_stability": "unknown",
                    "note": "Baseline assumes no method-specific stability differences",
                }

                examples.append(
                    {
                        "input": json.dumps(input_dict),
                        "output": json.dumps(output_dict),
                        "predict_maf_framework": json.dumps(predict_maf),
                        "predict_baseline": json.dumps(predict_baseline),
                        "metadata_method": m_name,
                        "metadata_feedback_strength": fb_str,
                        "metadata_round": round_t,
                    }
                )

        output["datasets"].append({"dataset": ds_name, "examples": examples})

    # Add analysis summary as a special dataset entry
    output["datasets"].append(
        {
            "dataset": "analysis_summary",
            "examples": [
                {
                    "input": json.dumps({"type": "hypothesis_test_summary"}),
                    "output": json.dumps(analysis),
                    "predict_maf_framework": json.dumps(
                        {"summary": "See output for full analysis"}
                    ),
                    "predict_baseline": json.dumps(
                        {"summary": "No hypothesis test performed"}
                    ),
                    "metadata_type": "summary",
                }
            ],
        }
    )

    return output


# =============================================================================
# STEP 9: MAIN ENTRY POINT
# =============================================================================
@logger.catch
def main() -> None:
    start_time = time.time()
    logger.info("=" * 60)
    logger.info("MAF Regression Experiment: Feedback Loop Calibration Stability")
    logger.info("=" * 60)
    logger.info(f"Config: N_ROUNDS={N_ROUNDS}, N_ENSEMBLE={N_ENSEMBLE}")
    logger.info(f"Config: JACOBIAN_ROUNDS={JACOBIAN_ROUNDS}")
    logger.info(f"Config: MAX_EXAMPLES={MAX_EXAMPLES} (0=all)")

    # Load data
    try:
        datasets = load_and_parse_data(INPUT_FILE)
    except FileNotFoundError:
        logger.exception(f"Data file not found: {INPUT_FILE}")
        raise
    except json.JSONDecodeError:
        logger.exception(f"Invalid JSON in data file: {INPUT_FILE}")
        raise

    logger.info(f"Loaded {len(datasets)} datasets: {list(datasets.keys())}")

    # Optionally limit examples per split
    if MAX_EXAMPLES > 0:
        logger.info(f"Limiting to {MAX_EXAMPLES} examples per split")
        for ds_name in datasets:
            for split_key in ["X_train", "y_train", "X_cal", "y_cal", "X_test", "y_test"]:
                arr = datasets[ds_name][split_key]
                if len(arr) > MAX_EXAMPLES:
                    datasets[ds_name][split_key] = arr[:MAX_EXAMPLES]

    # Validate: each dataset must have at least 10 samples in train/cal/test
    for ds_name in list(datasets.keys()):
        ds = datasets[ds_name]
        n_train = len(ds["X_train"])
        n_cal = len(ds["X_cal"])
        n_test = len(ds["X_test"])
        if n_train < 10 or n_cal < 5 or n_test < 5:
            logger.warning(
                f"Skipping {ds_name}: insufficient data "
                f"(train={n_train}, cal={n_cal}, test={n_test}). "
                f"Need train>=10, cal>=5, test>=5."
            )
            del datasets[ds_name]

    if not datasets:
        logger.error("No datasets with sufficient data. Aborting.")
        sys.exit(1)

    # Run experiment for each dataset
    all_results: dict = {}
    for ds_name, ds_data in datasets.items():
        ds_start = time.time()
        logger.info(
            f"Running feedback loop for {ds_name} "
            f"(fb={ds_data['feedback_strength']}, "
            f"train={len(ds_data['X_train'])}, "
            f"cal={len(ds_data['X_cal'])}, "
            f"test={len(ds_data['X_test'])})"
        )
        all_results[ds_name] = run_experiment_for_dataset(ds_name, ds_data)
        ds_elapsed = time.time() - ds_start
        logger.info(f"  Completed {ds_name} in {ds_elapsed:.1f}s")

    # Analyze results
    logger.info("Analyzing results...")
    analysis = analyze_results(all_results)

    # Log key findings
    for ds_name in analysis["prediction_a_conformal_stable"]:
        pred_a = analysis["prediction_a_conformal_stable"][ds_name]
        logger.info(
            f"  {ds_name} - Conformal ACI avg MAF: "
            f"{pred_a['conformal_avg_maf']:.4f}, "
            f"stable: {pred_a['is_stable']}"
            if pred_a["conformal_avg_maf"] is not None
            else f"  {ds_name} - Conformal ACI avg MAF: N/A"
        )

    for ds_name in analysis["prediction_b_ensemble_worst"]:
        pred_b = analysis["prediction_b_ensemble_worst"][ds_name]
        logger.info(
            f"  {ds_name} - Worst method: {pred_b['worst_method']}, "
            f"ensemble_is_worst: {pred_b['ensemble_is_worst']}"
        )

    for ds_name in analysis["prediction_c_maf_correlation"]:
        pred_c = analysis["prediction_c_maf_correlation"][ds_name]
        if pred_c["pearson_r"] is not None:
            logger.info(
                f"  {ds_name} - Emp-Jac MAF correlation: "
                f"r={pred_c['pearson_r']:.4f} (n={pred_c['n_points']})"
            )

    # Format output
    datasets_meta = {
        name: {"feedback_strength": d["feedback_strength"]}
        for name, d in datasets.items()
    }
    output = format_output(
        all_results=all_results,
        analysis=analysis,
        datasets_meta=datasets_meta,
    )

    # Write output
    OUTPUT_FILE.write_text(json.dumps(output, indent=2))

    elapsed = time.time() - start_time
    total_examples = sum(len(d["examples"]) for d in output["datasets"])
    logger.info(f"Experiment completed in {elapsed:.1f}s")
    logger.info(f"Total examples: {total_examples}")
    logger.info(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
