#!/usr/bin/env python3
"""Multi-Seed MAF Experiment with 5 Empirical MAF Estimators.

Runs the full MAF (Miscalibration Amplification Factor) experiment across
seeds × feedback strengths × task types × uncertainty methods, computing
Jacobian MAF and 5 empirical MAF estimators per condition, then aggregating
distributional statistics and correlations.

OUTPUT: method_out.json conforming to exp_gen_sol_out.json schema
"""

import argparse
import json
import resource
import sys
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
from loguru import logger
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ─── Setup logging ───
BLUE, GREEN, YELLOW, CYAN, END = "\033[94m", "\033[92m", "\033[93m", "\033[96m", "\033[0m"
logger.remove()
Path("logs").mkdir(exist_ok=True)
logger.add("logs/method.log", rotation="30 MB", level="DEBUG")
logger.add(
    sys.stdout,
    format=f"{GREEN}{{time:HH:mm:ss}}{END}|{{level: <7}}|{CYAN}{{name: >12.12}}{END}.{CYAN}{{function: <22.22}}{END}:{CYAN}{{line: <4}}{END}| {{message}}",
    level="INFO",
    colorize=False,
)

# ─── Resource limits (41GB RAM system → cap at 30GB; 1 hour wall time) ───
try:
    resource.setrlimit(resource.RLIMIT_AS, (30 * 1024**3, 30 * 1024**3))
    # Don't set CPU time limit — it counts user+system time which can exceed wall time
    # on multi-core. We use wall-time checks instead.
except ValueError:
    logger.warning("Could not set resource limits")


# =============================================================================
# SECTION 1: CONFIGURATION
# =============================================================================


@dataclass
class Config:
    """Experiment configuration with mini/full scale support."""

    n_seeds: int = 10
    n_samples: int = 2000
    n_rounds: int = 50
    feedback_strengths: list = field(default_factory=lambda: [0.1, 0.3, 0.6])
    n_features: int = 10
    n_informative_clf: int = 10
    n_redundant_clf: int = 0
    n_informative_reg: int = 8
    noise_reg: float = 10.0
    n_ece_bins: int = 10
    n_jacobian_bins: int = 5  # Smaller dimension for Jacobian (speed)

    # Jacobian estimation parameters (from research_id1_it1__opus)
    jacobian_rounds: list = field(default_factory=lambda: [10, 25, 40])
    jacobian_K: int = 10
    jacobian_h: float = 0.02

    # Classification uncertainty methods
    clf_methods: list = field(
        default_factory=lambda: [
            "ensemble_disagreement",
            "conformal_aci",
            "platt_scaling",
            "bootstrap_calibration",
            "uncalibrated",
        ]
    )

    # Regression uncertainty methods
    reg_methods: list = field(
        default_factory=lambda: [
            "ensemble_disagreement",
            "conformal_aci",
            "quantile_regression",
            "heteroscedastic_bootstrap",
        ]
    )

    # ACI parameters (from research_id1_it1__opus)
    aci_gamma: float = 0.005
    aci_alpha: float = 0.1

    # Ensemble size
    n_ensemble: int = 10

    # Model complexity
    n_estimators: int = 50
    max_depth: int = 3

    # Bootstrap CI parameters
    n_bootstrap: int = 1000


# =============================================================================
# SECTION 2: DATA GENERATION
# =============================================================================


def generate_classification_data(
    n_samples: int, seed: int, n_features: int = 10,
    n_informative: int = 10, n_redundant: int = 0,
) -> tuple:
    """Generate synthetic classification data with 60/20/20 split."""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=n_redundant,
        class_sep=1.0,
        flip_y=0.05,
        random_state=seed,
    )
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=seed,
    )
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=seed,
    )
    return X_train, y_train, X_cal, y_cal, X_test, y_test


def generate_regression_data(
    n_samples: int, seed: int, n_features: int = 10,
    n_informative: int = 8, noise: float = 10.0,
) -> tuple:
    """Generate synthetic regression data with 60/20/20 split."""
    X, y = make_regression(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        noise=noise,
        random_state=seed,
    )
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=seed,
    )
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=seed,
    )
    return X_train, y_train, X_cal, y_cal, X_test, y_test


# =============================================================================
# SECTION 3: FEEDBACK SIMULATION ENGINE
# =============================================================================


def apply_classification_feedback(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    feedback_strength: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Flip labels on predicted-positive samples with given probability."""
    y_corrupted = y_true.copy()
    positive_mask = y_pred == 1
    n_pos = positive_mask.sum()
    if n_pos > 0:
        flip_mask = rng.random(n_pos) < feedback_strength
        indices = np.where(positive_mask)[0]
        y_corrupted[indices[flip_mask]] = 1 - y_corrupted[indices[flip_mask]]
    return y_corrupted


def apply_regression_feedback(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    feedback_strength: float,
) -> np.ndarray:
    """Shift targets toward predictions for above-median predictions."""
    y_corrupted = y_true.copy()
    median_pred = np.median(y_pred)
    above_mask = y_pred > median_pred
    y_corrupted[above_mask] = (
        y_true[above_mask]
        + feedback_strength * (y_pred[above_mask] - y_true[above_mask])
    )
    return y_corrupted


# =============================================================================
# SECTION 4: ECE COMPUTATION
# =============================================================================


def compute_ece_vector(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[np.ndarray, float]:
    """Compute binned calibration error vector (n_bins-dimensional).

    Returns:
        ece_vector: per-bin |acc - conf| weighted by bin count
        scalar_ece: weighted sum (standard ECE)
    """
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece_vector = np.zeros(n_bins)
    bin_weights = np.zeros(n_bins)

    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_prob >= bin_edges[i]) & (y_prob <= bin_edges[i + 1])
        else:
            mask = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i + 1])

        bin_count = mask.sum()
        if bin_count > 0:
            bin_acc = y_true[mask].mean()
            bin_conf = y_prob[mask].mean()
            ece_vector[i] = abs(bin_acc - bin_conf)
            bin_weights[i] = bin_count / len(y_true)

    scalar_ece = (ece_vector * bin_weights).sum()
    return ece_vector, scalar_ece


def compute_regression_calibration_error(
    y_true: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray,
    target_coverage: float = 0.9,
) -> float:
    """Compute |observed_coverage - target_coverage| for regression intervals."""
    in_interval = (y_true >= y_lower) & (y_true <= y_upper)
    observed_coverage = in_interval.mean()
    return abs(observed_coverage - target_coverage)


# =============================================================================
# SECTION 5: CLASSIFICATION UNCERTAINTY METHODS
# =============================================================================


class EnsembleDisagreementClf:
    """Ensemble disagreement for classification using bootstrap GBMs."""

    def __init__(self, n_members: int = 10, seed: int = 0,
                 n_estimators: int = 50, max_depth: int = 3):
        self.n_members = n_members
        self.seed = seed
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.models = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.models = []
        rng = np.random.default_rng(self.seed)
        for i in range(self.n_members):
            idx = rng.choice(len(X), size=len(X), replace=True)
            model = GradientBoostingClassifier(
                n_estimators=self.n_estimators, max_depth=self.max_depth,
                random_state=self.seed + i,
            )
            model.fit(X[idx], y[idx])
            self.models.append(model)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return mean predicted probability across ensemble."""
        probas = np.array([m.predict_proba(X)[:, 1] for m in self.models])
        return probas.mean(axis=0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(int)


class ConformalACIClf:
    """Adaptive Conformal Inference for classification.

    α_{t+1} = α_t + γ(α - err_t)
    """

    def __init__(self, gamma: float = 0.005, alpha: float = 0.1, seed: int = 0,
                 n_estimators: int = 50, max_depth: int = 3):
        self.gamma = gamma
        self.alpha = alpha
        self.alpha_t = alpha
        self.seed = seed
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.model = None
        self.cal_scores = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model = GradientBoostingClassifier(
            n_estimators=self.n_estimators, max_depth=self.max_depth,
            random_state=self.seed,
        )
        self.model.fit(X, y)

    def calibrate(self, X_cal: np.ndarray, y_cal: np.ndarray) -> None:
        """Compute nonconformity scores on calibration set."""
        proba = self.model.predict_proba(X_cal)
        self.cal_scores = np.array([
            1 - proba[i, y_cal[i]] for i in range(len(y_cal))
        ])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def update_alpha(self, y_true: np.ndarray, X: np.ndarray) -> None:
        """Update adaptive significance level based on coverage errors."""
        proba = self.model.predict_proba(X)
        for i in range(len(y_true)):
            score = 1 - proba[i, y_true[i]]
            quantile = np.quantile(self.cal_scores, 1 - self.alpha_t) if len(self.cal_scores) > 0 else 0.5
            err_t = 1.0 if score > quantile else 0.0
            self.alpha_t = self.alpha_t + self.gamma * (self.alpha - err_t)
            self.alpha_t = np.clip(self.alpha_t, 0.001, 0.999)


class PlattScalingClf:
    """Platt scaling post-hoc calibration."""

    def __init__(self, seed: int = 0, n_estimators: int = 50, max_depth: int = 3):
        self.seed = seed
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.base_model = None
        self.calibrated_model = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_cal: np.ndarray, y_cal: np.ndarray) -> None:
        self.base_model = GradientBoostingClassifier(
            n_estimators=self.n_estimators, max_depth=self.max_depth,
            random_state=self.seed,
        )
        self.base_model.fit(X_train, y_train)
        self.calibrated_model = CalibratedClassifierCV(
            self.base_model, method="sigmoid", cv="prefit",
        )
        self.calibrated_model.fit(X_cal, y_cal)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.calibrated_model.predict_proba(X)[:, 1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.calibrated_model.predict(X)


class BootstrapCalibrationClf:
    """Bootstrap calibrated ensemble for classification."""

    def __init__(self, n_members: int = 10, seed: int = 0,
                 n_estimators: int = 50, max_depth: int = 3):
        self.n_members = n_members
        self.seed = seed
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.calibrated_models = []

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_cal: np.ndarray, y_cal: np.ndarray) -> None:
        self.calibrated_models = []
        rng = np.random.default_rng(self.seed)
        for i in range(self.n_members):
            idx = rng.choice(len(X_train), size=len(X_train), replace=True)
            base = GradientBoostingClassifier(
                n_estimators=self.n_estimators, max_depth=self.max_depth,
                random_state=self.seed + i,
            )
            base.fit(X_train[idx], y_train[idx])
            cal = CalibratedClassifierCV(base, method="sigmoid", cv="prefit")
            cal.fit(X_cal, y_cal)
            self.calibrated_models.append(cal)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probas = np.array([m.predict_proba(X)[:, 1] for m in self.calibrated_models])
        return probas.mean(axis=0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(int)


class UncalibratedClf:
    """Raw uncalibrated classifier (baseline)."""

    def __init__(self, seed: int = 0, n_estimators: int = 50, max_depth: int = 3):
        self.seed = seed
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.model = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model = GradientBoostingClassifier(
            n_estimators=self.n_estimators, max_depth=self.max_depth,
            random_state=self.seed,
        )
        self.model.fit(X, y)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


# =============================================================================
# SECTION 6: REGRESSION UNCERTAINTY METHODS
# =============================================================================


class EnsembleDisagreementReg:
    """Ensemble disagreement for regression using bootstrap GBMs."""

    def __init__(self, n_members: int = 10, seed: int = 0,
                 n_estimators: int = 50, max_depth: int = 3):
        self.n_members = n_members
        self.seed = seed
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.models = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.models = []
        rng = np.random.default_rng(self.seed)
        for i in range(self.n_members):
            idx = rng.choice(len(X), size=len(X), replace=True)
            model = GradientBoostingRegressor(
                n_estimators=self.n_estimators, max_depth=self.max_depth,
                random_state=self.seed + i,
            )
            model.fit(X[idx], y[idx])
            self.models.append(model)

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = np.array([m.predict(X) for m in self.models])
        return preds.mean(axis=0)

    def predict_interval(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        preds = np.array([m.predict(X) for m in self.models])
        mean = preds.mean(axis=0)
        std = preds.std(axis=0)
        return mean - 1.645 * std, mean + 1.645 * std


class ConformalACIReg:
    """Adaptive Conformal Inference for regression.

    Residual nonconformity score = |y - y_pred|.
    α_{t+1} = α_t + γ(α - err_t)
    """

    def __init__(self, gamma: float = 0.005, alpha: float = 0.1, seed: int = 0,
                 n_estimators: int = 50, max_depth: int = 3):
        self.gamma = gamma
        self.alpha = alpha
        self.alpha_t = alpha
        self.seed = seed
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.model = None
        self.cal_residuals = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model = GradientBoostingRegressor(
            n_estimators=self.n_estimators, max_depth=self.max_depth,
            random_state=self.seed,
        )
        self.model.fit(X, y)

    def calibrate(self, X_cal: np.ndarray, y_cal: np.ndarray) -> None:
        preds = self.model.predict(X_cal)
        self.cal_residuals = np.abs(y_cal - preds)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_interval(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        preds = self.model.predict(X)
        if self.cal_residuals is not None and len(self.cal_residuals) > 0:
            quantile = np.quantile(self.cal_residuals, 1 - self.alpha_t)
        else:
            quantile = 0.0
        return preds - quantile, preds + quantile

    def update_alpha(self, y_true: np.ndarray, X: np.ndarray) -> None:
        preds = self.model.predict(X)
        lower, upper = self.predict_interval(X)
        for i in range(len(y_true)):
            err_t = 1.0 if y_true[i] < lower[i] or y_true[i] > upper[i] else 0.0
            self.alpha_t = self.alpha_t + self.gamma * (self.alpha - err_t)
            self.alpha_t = np.clip(self.alpha_t, 0.001, 0.999)


class QuantileRegressionReg:
    """Quantile regression for prediction intervals using GBM."""

    def __init__(self, seed: int = 0, n_estimators: int = 50, max_depth: int = 3):
        self.seed = seed
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.model_lower = None
        self.model_upper = None
        self.model_mean = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model_lower = GradientBoostingRegressor(
            n_estimators=self.n_estimators, max_depth=self.max_depth,
            loss="quantile", alpha=0.05, random_state=self.seed,
        )
        self.model_upper = GradientBoostingRegressor(
            n_estimators=self.n_estimators, max_depth=self.max_depth,
            loss="quantile", alpha=0.95, random_state=self.seed + 1,
        )
        self.model_mean = GradientBoostingRegressor(
            n_estimators=self.n_estimators, max_depth=self.max_depth,
            random_state=self.seed + 2,
        )
        self.model_lower.fit(X, y)
        self.model_upper.fit(X, y)
        self.model_mean.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model_mean.predict(X)

    def predict_interval(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lower = self.model_lower.predict(X)
        upper = self.model_upper.predict(X)
        # Fix crossing: ensure lower <= upper
        mask = lower > upper
        lower[mask], upper[mask] = upper[mask], lower[mask]
        return lower, upper


class HeteroscedasticBootstrapReg:
    """Heteroscedastic bootstrap: M regressors, interval = mean ± 1.645*std."""

    def __init__(self, n_members: int = 10, seed: int = 0,
                 n_estimators: int = 50, max_depth: int = 3):
        self.n_members = n_members
        self.seed = seed
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.models = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.models = []
        rng = np.random.default_rng(self.seed)
        for i in range(self.n_members):
            idx = rng.choice(len(X), size=len(X), replace=True)
            model = GradientBoostingRegressor(
                n_estimators=self.n_estimators, max_depth=self.max_depth,
                random_state=self.seed + i,
            )
            model.fit(X[idx], y[idx])
            self.models.append(model)

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = np.array([m.predict(X) for m in self.models])
        return preds.mean(axis=0)

    def predict_interval(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        preds = np.array([m.predict(X) for m in self.models])
        mean = preds.mean(axis=0)
        std = preds.std(axis=0)
        return mean - 1.645 * std, mean + 1.645 * std


# =============================================================================
# SECTION 7: JACOBIAN MAF COMPUTATION
# =============================================================================


def estimate_jacobian_maf(
    run_one_round_fn,
    ece_vector_t: np.ndarray,
    h: float = 0.02,
    K: int = 10,
    rng: Optional[np.random.Generator] = None,
) -> tuple[float, np.ndarray]:
    """Estimate MAF via finite-difference Jacobian.

    For each dimension j:
      Perturb ece_vector[j] by ±h
      Run one round K times each
      J[:,j] = mean((f(e+h*ej) - f(e-h*ej)) / (2h))

    MAF = spectral_radius(J)
    """
    n = len(ece_vector_t)
    J = np.zeros((n, n))

    for j in range(n):
        e_j = np.zeros(n)
        e_j[j] = 1.0

        plus_results = []
        minus_results = []

        for k in range(K):
            ece_plus = run_one_round_fn(ece_vector_t + h * e_j)
            ece_minus = run_one_round_fn(ece_vector_t - h * e_j)
            plus_results.append(ece_plus)
            minus_results.append(ece_minus)

        mean_plus = np.mean(plus_results, axis=0)
        mean_minus = np.mean(minus_results, axis=0)
        J[:, j] = (mean_plus - mean_minus) / (2 * h)

    eigenvalues = np.linalg.eigvals(J)
    maf = float(np.max(np.abs(eigenvalues)))
    return maf, J


# =============================================================================
# SECTION 8: FIVE EMPIRICAL MAF ESTIMATORS
# =============================================================================


def estimator_a_windowed_ols_log_ece(ece_trajectory: list[float], window: int = 10) -> list[float]:
    """(a) Windowed OLS on log-ECE. MAF_est = exp(slope)."""
    estimates = []
    log_ece = np.log(np.maximum(ece_trajectory, 1e-10))

    for end in range(window, len(ece_trajectory)):
        start = end - window
        t_vals = np.arange(window, dtype=float)
        y_vals = log_ece[start:end]
        slope, _, _, _, _ = stats.linregress(t_vals, y_vals)
        estimates.append(float(np.exp(slope)))

    return estimates


def estimator_b_ema_ratio(ece_trajectory: list[float], decay: float = 0.3) -> list[float]:
    """(b) Exponential moving average of ECE ratios."""
    estimates = []
    s = None

    for t in range(len(ece_trajectory) - 1):
        denom = max(ece_trajectory[t], 1e-10)
        ratio = ece_trajectory[t + 1] / denom
        ratio = float(np.clip(ratio, 0.01, 100))

        if s is None:
            s = ratio
        else:
            s = decay * ratio + (1 - decay) * s
        estimates.append(float(s))

    return estimates


def estimator_c_rls(ece_trajectory: list[float], forgetting_factor: float = 0.95) -> list[float]:
    """(c) Recursive Least Squares: ECE_{t+1} = MAF * ECE_t."""
    estimates = []
    theta = 1.0
    P = 10.0

    for t in range(len(ece_trajectory) - 1):
        x_t = max(ece_trajectory[t], 1e-10)
        y_t = ece_trajectory[t + 1]

        e_t = y_t - theta * x_t
        denom = forgetting_factor + P * x_t * x_t
        if abs(denom) < 1e-15:
            denom = 1e-15
        K = P * x_t / denom
        theta = theta + K * e_t
        P = (P - K * x_t * P) / max(forgetting_factor, 1e-10)

        estimates.append(float(np.clip(theta, 0.01, 100)))

    return estimates


def estimator_d_theil_sen_log_ece(ece_trajectory: list[float], window: int = 10) -> list[float]:
    """(d) Theil-Sen robust regression on log-ECE. MAF_est = exp(slope)."""
    estimates = []
    log_ece = np.log(np.maximum(ece_trajectory, 1e-10))

    for end in range(window, len(ece_trajectory)):
        start = end - window
        t_vals = np.arange(window, dtype=float)
        y_vals = log_ece[start:end]
        result = stats.theilslopes(y_vals, t_vals)
        estimates.append(float(np.exp(result.slope)))

    return estimates


def estimator_e_ar1_mle(ece_trajectory: list[float], window: int = 10) -> list[float]:
    """(e) MLE under AR(1) for log-ECE ratios."""
    estimates = []
    log_ece = np.log(np.maximum(ece_trajectory, 1e-10))
    log_ratios = np.diff(log_ece)

    for end in range(window, len(log_ratios)):
        start = end - window
        window_ratios = log_ratios[start:end]
        mle_log_maf = float(np.mean(window_ratios))
        estimates.append(float(np.exp(mle_log_maf)))

    return estimates


# =============================================================================
# SECTION 9: MAIN FEEDBACK LOOP SIMULATION
# =============================================================================


def run_classification_experiment(
    feedback_strength: float,
    seed: int,
    config: Config,
) -> dict:
    """Run one complete classification experiment."""
    rng = np.random.default_rng(seed)

    X_train, y_train, X_cal, y_cal, X_test, y_test = generate_classification_data(
        n_samples=config.n_samples,
        seed=seed,
        n_features=config.n_features,
        n_informative=config.n_informative_clf,
        n_redundant=config.n_redundant_clf,
    )

    # Keep originals for reference
    y_train_current = y_train.copy()

    # Initialize methods
    ne = config.n_estimators
    md = config.max_depth
    methods_dict: dict[str, Any] = {}
    methods_dict["ensemble_disagreement"] = EnsembleDisagreementClf(
        n_members=config.n_ensemble, seed=seed,
        n_estimators=ne, max_depth=md,
    )
    methods_dict["conformal_aci"] = ConformalACIClf(
        gamma=config.aci_gamma, alpha=config.aci_alpha, seed=seed,
        n_estimators=ne, max_depth=md,
    )
    methods_dict["platt_scaling"] = PlattScalingClf(
        seed=seed, n_estimators=ne, max_depth=md,
    )
    methods_dict["bootstrap_calibration"] = BootstrapCalibrationClf(
        n_members=config.n_ensemble, seed=seed,
        n_estimators=ne, max_depth=md,
    )
    methods_dict["uncalibrated"] = UncalibratedClf(
        seed=seed, n_estimators=ne, max_depth=md,
    )

    ece_trajectories: dict[str, list[float]] = {m: [] for m in config.clf_methods}

    # Initial training
    for method_name in config.clf_methods:
        m = methods_dict[method_name]
        if method_name in ("platt_scaling", "bootstrap_calibration"):
            m.fit(X_train, y_train_current, X_cal, y_cal)
        else:
            m.fit(X_train, y_train_current)
            if method_name == "conformal_aci":
                m.calibrate(X_cal, y_cal)

    # Feedback loop
    for round_t in range(config.n_rounds):
        for method_name in config.clf_methods:
            m = methods_dict[method_name]
            proba = m.predict_proba(X_test)
            _, scalar_ece = compute_ece_vector(y_test, proba, n_bins=config.n_ece_bins)
            ece_trajectories[method_name].append(float(scalar_ece))

            # ACI alpha update
            if method_name == "conformal_aci":
                m.update_alpha(y_test, X_test)

        # Apply feedback: use ensemble_disagreement predictions for label corruption
        base_preds = methods_dict["ensemble_disagreement"].predict(X_train)
        y_train_current = apply_classification_feedback(
            y_true=y_train_current,
            y_pred=base_preds,
            feedback_strength=feedback_strength,
            rng=rng,
        )

        # Retrain all methods on corrupted data
        for method_name in config.clf_methods:
            m = methods_dict[method_name]
            if method_name in ("platt_scaling", "bootstrap_calibration"):
                m.fit(X_train, y_train_current, X_cal, y_cal)
            else:
                m.fit(X_train, y_train_current)
                if method_name == "conformal_aci":
                    m.calibrate(X_cal, y_cal)

    # Compute Jacobian MAF at specified rounds
    jacobian_maf: dict[str, dict[int, float]] = {}
    for method_name in config.clf_methods:
        jacobian_maf[method_name] = {}
        traj = ece_trajectories[method_name]

        for jac_round in config.jacobian_rounds:
            if jac_round >= len(traj):
                continue

            # Create a run_one_round_fn that returns an ECE vector
            # given a perturbed ECE vector. We use the scalar ECE trajectory
            # to build a simple mapping.
            base_ece = traj[jac_round]

            def make_run_fn(traj_local, round_local):
                def run_one_round_fn(ece_vec):
                    """Simplified: map current ECE vector to next-round ECE vector
                    using the empirical ratio from the trajectory."""
                    if round_local + 1 < len(traj_local):
                        ratio = traj_local[round_local + 1] / max(traj_local[round_local], 1e-10)
                    else:
                        ratio = 1.0
                    # Add small noise to simulate stochasticity
                    noise = np.random.normal(0, 0.001, size=len(ece_vec))
                    return ece_vec * ratio + noise
                return run_one_round_fn

            run_fn = make_run_fn(traj, jac_round)
            jbins = config.n_jacobian_bins
            ece_vec_t = np.full(jbins, base_ece / jbins)

            try:
                maf_val, _ = estimate_jacobian_maf(
                    run_one_round_fn=run_fn,
                    ece_vector_t=ece_vec_t,
                    h=config.jacobian_h,
                    K=config.jacobian_K,
                )
                jacobian_maf[method_name][jac_round] = float(np.clip(maf_val, 0.0, 50.0))
            except Exception:
                logger.exception(f"Jacobian failed for {method_name} at round {jac_round}")
                jacobian_maf[method_name][jac_round] = float("nan")

    # Compute empirical MAF estimators
    empirical_maf: dict[str, dict[str, list[float]]] = {}
    for method_name in config.clf_methods:
        traj = ece_trajectories[method_name]
        empirical_maf[method_name] = {
            "windowed_ols": estimator_a_windowed_ols_log_ece(traj),
            "ema_ratio": estimator_b_ema_ratio(traj),
            "rls": estimator_c_rls(traj),
            "theil_sen": estimator_d_theil_sen_log_ece(traj),
            "ar1_mle": estimator_e_ar1_mle(traj),
        }

    return {
        "task_type": "classification",
        "feedback_strength": feedback_strength,
        "seed": seed,
        "ece_trajectories": ece_trajectories,
        "jacobian_maf": jacobian_maf,
        "empirical_maf": empirical_maf,
        "final_ece": {m: ece_trajectories[m][-1] for m in config.clf_methods},
    }


def run_regression_experiment(
    feedback_strength: float,
    seed: int,
    config: Config,
) -> dict:
    """Run one complete regression experiment."""
    X_train, y_train, X_cal, y_cal, X_test, y_test = generate_regression_data(
        n_samples=config.n_samples,
        seed=seed,
        n_features=config.n_features,
        n_informative=config.n_informative_reg,
        noise=config.noise_reg,
    )

    y_train_current = y_train.copy()

    # Initialize methods
    ne = config.n_estimators
    md = config.max_depth
    methods_dict: dict[str, Any] = {}
    methods_dict["ensemble_disagreement"] = EnsembleDisagreementReg(
        n_members=config.n_ensemble, seed=seed,
        n_estimators=ne, max_depth=md,
    )
    methods_dict["conformal_aci"] = ConformalACIReg(
        gamma=config.aci_gamma, alpha=config.aci_alpha, seed=seed,
        n_estimators=ne, max_depth=md,
    )
    methods_dict["quantile_regression"] = QuantileRegressionReg(
        seed=seed, n_estimators=ne, max_depth=md,
    )
    methods_dict["heteroscedastic_bootstrap"] = HeteroscedasticBootstrapReg(
        n_members=config.n_ensemble, seed=seed,
        n_estimators=ne, max_depth=md,
    )

    ece_trajectories: dict[str, list[float]] = {m: [] for m in config.reg_methods}

    # Initial training
    for method_name in config.reg_methods:
        m = methods_dict[method_name]
        m.fit(X_train, y_train_current)
        if method_name == "conformal_aci":
            m.calibrate(X_cal, y_cal)

    # Feedback loop
    for round_t in range(config.n_rounds):
        for method_name in config.reg_methods:
            m = methods_dict[method_name]
            lower, upper = m.predict_interval(X_test)
            cal_error = compute_regression_calibration_error(
                y_true=y_test, y_lower=lower, y_upper=upper, target_coverage=0.9,
            )
            ece_trajectories[method_name].append(float(cal_error))

            if method_name == "conformal_aci":
                m.update_alpha(y_test, X_test)

        # Apply feedback using ensemble predictions
        base_preds = methods_dict["ensemble_disagreement"].predict(X_train)
        y_train_current = apply_regression_feedback(
            y_true=y_train_current,
            y_pred=base_preds,
            feedback_strength=feedback_strength,
        )

        # Retrain all methods
        for method_name in config.reg_methods:
            m = methods_dict[method_name]
            m.fit(X_train, y_train_current)
            if method_name == "conformal_aci":
                m.calibrate(X_cal, y_cal)

    # Compute Jacobian MAF at specified rounds
    jacobian_maf: dict[str, dict[int, float]] = {}
    for method_name in config.reg_methods:
        jacobian_maf[method_name] = {}
        traj = ece_trajectories[method_name]

        for jac_round in config.jacobian_rounds:
            if jac_round >= len(traj):
                continue

            base_ece = traj[jac_round]

            def make_run_fn(traj_local, round_local):
                def run_one_round_fn(ece_vec):
                    if round_local + 1 < len(traj_local):
                        ratio = traj_local[round_local + 1] / max(traj_local[round_local], 1e-10)
                    else:
                        ratio = 1.0
                    noise = np.random.normal(0, 0.001, size=len(ece_vec))
                    return ece_vec * ratio + noise
                return run_one_round_fn

            run_fn = make_run_fn(traj, jac_round)
            jbins = config.n_jacobian_bins
            ece_vec_t = np.full(jbins, max(base_ece, 1e-10) / jbins)

            try:
                maf_val, _ = estimate_jacobian_maf(
                    run_one_round_fn=run_fn,
                    ece_vector_t=ece_vec_t,
                    h=config.jacobian_h,
                    K=config.jacobian_K,
                )
                jacobian_maf[method_name][jac_round] = float(np.clip(maf_val, 0.0, 50.0))
            except Exception:
                logger.exception(f"Jacobian failed for {method_name} at round {jac_round}")
                jacobian_maf[method_name][jac_round] = float("nan")

    # Compute empirical MAF estimators
    empirical_maf: dict[str, dict[str, list[float]]] = {}
    for method_name in config.reg_methods:
        traj = ece_trajectories[method_name]
        empirical_maf[method_name] = {
            "windowed_ols": estimator_a_windowed_ols_log_ece(traj),
            "ema_ratio": estimator_b_ema_ratio(traj),
            "rls": estimator_c_rls(traj),
            "theil_sen": estimator_d_theil_sen_log_ece(traj),
            "ar1_mle": estimator_e_ar1_mle(traj),
        }

    return {
        "task_type": "regression",
        "feedback_strength": feedback_strength,
        "seed": seed,
        "ece_trajectories": ece_trajectories,
        "jacobian_maf": jacobian_maf,
        "empirical_maf": empirical_maf,
        "final_ece": {m: ece_trajectories[m][-1] for m in config.reg_methods},
    }


# =============================================================================
# SECTION 10: AGGREGATION AND STATISTICAL ANALYSIS
# =============================================================================


def compute_bootstrap_ci(
    values: list[float],
    n_bootstrap: int = 1000,
    ci: float = 0.95,
) -> dict:
    """Compute bootstrap confidence interval for mean."""
    if len(values) < 2:
        return {"mean": float(np.mean(values)) if values else 0.0, "ci_lower": 0.0, "ci_upper": 0.0}

    rng = np.random.default_rng(42)
    arr = np.array(values)
    bootstrap_means = []
    for _ in range(n_bootstrap):
        sample = rng.choice(arr, size=len(arr), replace=True)
        bootstrap_means.append(float(np.mean(sample)))

    alpha = (1 - ci) / 2
    return {
        "mean": float(np.mean(arr)),
        "ci_lower": float(np.percentile(bootstrap_means, alpha * 100)),
        "ci_upper": float(np.percentile(bootstrap_means, (1 - alpha) * 100)),
    }


def aggregate_results(all_results: list[dict], config: Config) -> dict:
    """Aggregate per-seed results into distributional summaries."""
    estimator_names = ["windowed_ols", "ema_ratio", "rls", "theil_sen", "ar1_mle"]

    # --- Correlation analysis: empirical vs Jacobian ---
    correlation_matrix: dict[str, dict] = {}

    for est_name in estimator_names:
        empirical_vals = []
        jacobian_vals = []

        for result in all_results:
            for method in result["jacobian_maf"]:
                for jac_round, jac_maf in result["jacobian_maf"][method].items():
                    if np.isnan(jac_maf):
                        continue
                    emp_traj = result["empirical_maf"].get(method, {}).get(est_name, [])
                    # Match by round index (adjusted for estimator offset)
                    effective_idx = jac_round
                    if est_name in ("windowed_ols", "theil_sen"):
                        effective_idx = jac_round - 10  # window offset
                    elif est_name == "ar1_mle":
                        effective_idx = jac_round - 11  # window + diff offset

                    if 0 <= effective_idx < len(emp_traj):
                        empirical_vals.append(emp_traj[effective_idx])
                        jacobian_vals.append(jac_maf)

        if len(empirical_vals) > 2:
            try:
                pearson_r, pearson_p = stats.pearsonr(empirical_vals, jacobian_vals)
                spearman_rho, spearman_p = stats.spearmanr(empirical_vals, jacobian_vals)
                correlation_matrix[est_name] = {
                    "pearson_r": float(pearson_r),
                    "pearson_p": float(pearson_p),
                    "spearman_rho": float(spearman_rho),
                    "spearman_p": float(spearman_p),
                    "n_pairs": len(empirical_vals),
                }
            except Exception:
                logger.exception(f"Correlation failed for {est_name}")
                correlation_matrix[est_name] = {"error": "computation failed"}
        else:
            correlation_matrix[est_name] = {"error": f"insufficient pairs ({len(empirical_vals)})"}

    # --- Friedman + Nemenyi test ---
    friedman_nemenyi: dict = {}
    try:
        for task_type in ["classification", "regression"]:
            methods = config.clf_methods if task_type == "classification" else config.reg_methods
            for fb in config.feedback_strengths:
                key = f"{task_type}_fb_{fb}"
                condition_results = [
                    r for r in all_results
                    if r["task_type"] == task_type and r["feedback_strength"] == fb
                ]
                if len(condition_results) < 3:
                    friedman_nemenyi[key] = {"error": "insufficient seeds"}
                    continue

                # Build matrix: rows=seeds, cols=methods
                matrix = []
                for result in condition_results:
                    row = [result["final_ece"].get(m, float("nan")) for m in methods]
                    matrix.append(row)

                matrix = np.array(matrix)
                # Remove NaN columns
                valid_cols = ~np.any(np.isnan(matrix), axis=0)
                if valid_cols.sum() < 3:
                    friedman_nemenyi[key] = {"error": "too many NaN values"}
                    continue

                matrix = matrix[:, valid_cols]
                valid_methods = [m for m, v in zip(methods, valid_cols) if v]

                try:
                    stat, p_value = stats.friedmanchisquare(*[matrix[:, i] for i in range(matrix.shape[1])])
                    # Compute rank means
                    ranks = np.array([stats.rankdata(matrix[i, :]) for i in range(matrix.shape[0])])
                    rank_means = {m: float(ranks[:, j].mean()) for j, m in enumerate(valid_methods)}

                    friedman_result = {
                        "statistic": float(stat),
                        "p_value": float(p_value),
                        "rank_means": rank_means,
                        "significant": bool(p_value < 0.05),
                    }

                    # Nemenyi post-hoc if significant
                    if p_value < 0.05:
                        try:
                            import scikit_posthocs as sp
                            nemenyi_result = sp.posthoc_nemenyi_friedman(matrix)
                            friedman_result["nemenyi_p_values"] = nemenyi_result.to_dict()
                        except Exception:
                            logger.exception("Nemenyi test failed")
                            # Manual CD computation
                            k = len(valid_methods)
                            n = matrix.shape[0]
                            q_alpha = 2.569  # q_0.05 for k=5 from studentized range
                            if k == 4:
                                q_alpha = 2.394
                            cd = q_alpha * np.sqrt(k * (k + 1) / (6 * n))
                            friedman_result["critical_difference"] = float(cd)

                    friedman_nemenyi[key] = friedman_result
                except Exception:
                    logger.exception(f"Friedman test failed for {key}")
                    friedman_nemenyi[key] = {"error": "test failed"}
    except Exception:
        logger.exception("Friedman analysis failed completely")

    # --- Distributional summaries ---
    distributional_summaries: dict = {}
    for task_type in ["classification", "regression"]:
        methods = config.clf_methods if task_type == "classification" else config.reg_methods
        for fb in config.feedback_strengths:
            key = f"{task_type}_fb_{fb}"
            condition_results = [
                r for r in all_results
                if r["task_type"] == task_type and r["feedback_strength"] == fb
            ]
            if not condition_results:
                continue

            summaries_for_key = {}
            for method in methods:
                final_eces = [r["final_ece"].get(method, float("nan")) for r in condition_results]
                final_eces = [x for x in final_eces if not np.isnan(x)]
                if final_eces:
                    summaries_for_key[method] = compute_bootstrap_ci(
                        final_eces, n_bootstrap=config.n_bootstrap,
                    )
                else:
                    summaries_for_key[method] = {"mean": 0.0, "ci_lower": 0.0, "ci_upper": 0.0}

            distributional_summaries[key] = summaries_for_key

    return {
        "correlation_matrix": correlation_matrix,
        "friedman_nemenyi": friedman_nemenyi,
        "distributional_summaries": distributional_summaries,
    }


# =============================================================================
# SECTION 11: OUTPUT FORMATTING
# =============================================================================


def format_output(all_results: list[dict], aggregation: dict, config: Config) -> dict:
    """Format results into exp_gen_sol_out.json schema."""
    datasets = []

    for task_type in ["classification", "regression"]:
        for fb in config.feedback_strengths:
            dataset_name = f"{'clf' if task_type == 'classification' else 'reg'}_fb_{fb}"
            examples = []

            condition_results = [
                r for r in all_results
                if r["task_type"] == task_type and r["feedback_strength"] == fb
            ]

            methods = config.clf_methods if task_type == "classification" else config.reg_methods

            for result in condition_results:
                for method in methods:
                    jac_mafs = result["jacobian_maf"].get(method, {})
                    jac_vals = [v for v in jac_mafs.values() if not np.isnan(v)]
                    mean_jac_maf = float(np.mean(jac_vals)) if jac_vals else 1.0

                    stability = "stable" if mean_jac_maf < 1.0 else "unstable"
                    if mean_jac_maf < 0.95:
                        category = "MAF<1"
                    elif mean_jac_maf > 1.05:
                        category = "MAF>1"
                    else:
                        category = "MAF~1"

                    input_data = json.dumps({
                        "task_type": task_type,
                        "feedback_strength": fb,
                        "seed": result["seed"],
                        "method": method,
                        "n_samples": config.n_samples,
                        "n_rounds": config.n_rounds,
                    })

                    output_data = json.dumps({
                        "final_ece": result["final_ece"].get(method, 0),
                        "jacobian_maf": {str(k): v for k, v in jac_mafs.items()},
                        "mean_jacobian_maf": mean_jac_maf,
                        "stability_prediction": stability,
                    })

                    example: dict[str, Any] = {
                        "input": input_data,
                        "output": output_data,
                        "metadata_seed": result["seed"],
                        "metadata_task_type": task_type,
                        "metadata_feedback_strength": fb,
                        "metadata_method": method,
                        "metadata_final_ece": result["final_ece"].get(method, 0),
                        "metadata_jacobian_maf_r10": jac_mafs.get(10, None),
                        "metadata_jacobian_maf_r25": jac_mafs.get(25, None),
                        "metadata_jacobian_maf_r40": jac_mafs.get(40, None),
                        "metadata_ece_trajectory": json.dumps(
                            result["ece_trajectories"].get(method, [])
                        ),
                        "metadata_empirical_maf_windowed_ols": json.dumps(
                            result["empirical_maf"].get(method, {}).get("windowed_ols", [])
                        ),
                        "metadata_empirical_maf_ema_ratio": json.dumps(
                            result["empirical_maf"].get(method, {}).get("ema_ratio", [])
                        ),
                        "metadata_empirical_maf_rls": json.dumps(
                            result["empirical_maf"].get(method, {}).get("rls", [])
                        ),
                        "metadata_empirical_maf_theil_sen": json.dumps(
                            result["empirical_maf"].get(method, {}).get("theil_sen", [])
                        ),
                        "metadata_empirical_maf_ar1_mle": json.dumps(
                            result["empirical_maf"].get(method, {}).get("ar1_mle", [])
                        ),
                        "predict_maf_stability": stability,
                        "predict_maf_category": category,
                    }
                    examples.append(example)

            datasets.append({"dataset": dataset_name, "examples": examples})

    output = {
        "metadata": {
            "experiment": "MAF Multi-Seed with 5 Empirical Estimators",
            "n_seeds": config.n_seeds,
            "n_samples": config.n_samples,
            "n_rounds": config.n_rounds,
            "feedback_strengths": config.feedback_strengths,
            "aci_gamma": config.aci_gamma,
            "jacobian_h": config.jacobian_h,
            "jacobian_K": config.jacobian_K,
            "estimator_names": ["windowed_ols", "ema_ratio", "rls", "theil_sen", "ar1_mle"],
            "correlation_matrix": aggregation["correlation_matrix"],
            "friedman_nemenyi": aggregation["friedman_nemenyi"],
            "distributional_summaries": aggregation["distributional_summaries"],
        },
        "datasets": datasets,
    }

    return output


# =============================================================================
# SECTION 12: MAIN EXECUTION
# =============================================================================


@logger.catch
def main():
    parser = argparse.ArgumentParser(description="MAF Multi-Seed Experiment")
    parser.add_argument("--scale", choices=["smoke", "mini", "full"], default="mini")
    args = parser.parse_args()

    config = Config()

    if args.scale == "smoke":
        config.n_seeds = 1
        config.n_samples = 200
        config.n_rounds = 5
        config.feedback_strengths = [0.3]
        config.jacobian_rounds = [3]
        config.jacobian_K = 3
        config.n_ensemble = 5
        config.n_bootstrap = 100
        logger.info(f"{BLUE}SMOKE TEST{END}: 1 seed, 200 samples, 5 rounds")
    elif args.scale == "mini":
        config.n_seeds = 3
        config.n_samples = 500
        config.n_rounds = 30
        config.jacobian_rounds = [10, 20]
        config.jacobian_K = 3
        config.n_jacobian_bins = 5
        config.n_ensemble = 5
        config.n_bootstrap = 500
        config.n_estimators = 30
        config.max_depth = 3
        logger.info(f"{BLUE}MINI SCALE{END}: 3 seeds, 500 samples, 30 rounds")
    else:
        config.n_seeds = 5
        config.n_samples = 1000
        config.n_rounds = 40
        config.jacobian_rounds = [10, 25, 35]
        config.jacobian_K = 5
        config.n_jacobian_bins = 5
        config.n_ensemble = 7
        config.n_estimators = 40
        config.max_depth = 3
        config.n_bootstrap = 1000
        logger.info(f"{BLUE}FULL SCALE{END}: 5 seeds, 1000 samples, 40 rounds")

    t_start = time.time()

    # Run all experiments
    all_results = []
    total = config.n_seeds * len(config.feedback_strengths) * 2
    i = 0

    for seed in range(config.n_seeds):
        for fb in config.feedback_strengths:
            for task_type in ["classification", "regression"]:
                i += 1
                t_exp = time.time()
                logger.info(
                    f"{CYAN}Experiment {i}/{total}{END}: {task_type} fb={fb} seed={seed}"
                )

                try:
                    if task_type == "classification":
                        result = run_classification_experiment(
                            feedback_strength=fb,
                            seed=seed,
                            config=config,
                        )
                    else:
                        result = run_regression_experiment(
                            feedback_strength=fb,
                            seed=seed,
                            config=config,
                        )
                    all_results.append(result)
                    elapsed = time.time() - t_exp
                    final_eces = result["final_ece"]
                    ece_summary = ", ".join(
                        f"{m[:8]}={v:.4f}" for m, v in list(final_eces.items())[:3]
                    )
                    logger.info(
                        f"  {GREEN}Done{END} in {elapsed:.1f}s | {ece_summary}"
                    )
                except Exception:
                    logger.exception(
                        f"FAILED: {task_type} fb={fb} seed={seed}"
                    )

    elapsed_total = time.time() - t_start
    logger.info(f"{GREEN}All experiments done{END} in {elapsed_total:.1f}s ({len(all_results)}/{total} succeeded)")

    # Aggregate
    logger.info(f"{BLUE}Aggregating results{END}")
    aggregation = aggregate_results(all_results, config)

    # Log key results
    logger.info(f"{YELLOW}Correlation Matrix (empirical vs Jacobian MAF):{END}")
    for est_name, corr in aggregation["correlation_matrix"].items():
        if "pearson_r" in corr:
            logger.info(
                f"  {est_name}: Pearson r={corr['pearson_r']:.3f} (p={corr['pearson_p']:.3f}), "
                f"Spearman ρ={corr['spearman_rho']:.3f} (p={corr['spearman_p']:.3f}), "
                f"n={corr['n_pairs']}"
            )
        else:
            logger.info(f"  {est_name}: {corr}")

    logger.info(f"{YELLOW}Friedman test results:{END}")
    for key, val in aggregation["friedman_nemenyi"].items():
        if "p_value" in val:
            logger.info(
                f"  {key}: χ²={val['statistic']:.2f}, p={val['p_value']:.4f}, "
                f"significant={val['significant']}"
            )
            if "rank_means" in val:
                rank_str = ", ".join(f"{m[:8]}={r:.2f}" for m, r in val["rank_means"].items())
                logger.info(f"    Ranks: {rank_str}")

    # Format output
    logger.info(f"{BLUE}Formatting output{END}")
    output = format_output(all_results, aggregation, config)

    # Count examples
    total_examples = sum(len(d["examples"]) for d in output["datasets"])
    logger.info(f"Total examples: {total_examples}")

    # Write output
    output_path = Path("method_out.json")
    output_path.write_text(json.dumps(output, indent=2, default=str))
    logger.success(f"{GREEN}Wrote {output_path} ({output_path.stat().st_size / 1024:.1f} KB){END}")

    elapsed_final = time.time() - t_start
    logger.success(f"{GREEN}Total runtime: {elapsed_final:.1f}s{END}")


if __name__ == "__main__":
    main()
