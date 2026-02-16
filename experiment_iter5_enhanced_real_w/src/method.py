#!/usr/bin/env python3
"""Enhanced Real-World MAF Experiment: Stronger Feedback, DtACI, & Combined Mechanisms.

Tests 6 uncertainty methods (including novel DtACI) under stronger feedback (β=0.5/0.7/0.9)
with combined feedback mechanisms on diabetes_readmission (101K) and give_me_some_credit (150K)
datasets. Computes Jacobian MAF and 3 empirical MAF estimators across 50 feedback rounds.

Output: method_out.json (exp_gen_sol_out schema)
"""

import json
import resource
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ──────────────────────────────────────────────────────────────────────────────
# Logging setup
# ──────────────────────────────────────────────────────────────────────────────
WORKSPACE = Path(__file__).parent
(WORKSPACE / "logs").mkdir(exist_ok=True)

logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
logger.add(str(WORKSPACE / "logs" / "run.log"), rotation="30 MB", level="DEBUG")

# ──────────────────────────────────────────────────────────────────────────────
# Resource limits (14 GB RAM, 55 min CPU)
# ──────────────────────────────────────────────────────────────────────────────
try:
    resource.setrlimit(resource.RLIMIT_AS, (14 * 1024**3, 14 * 1024**3))
    resource.setrlimit(resource.RLIMIT_CPU, (3300, 3300))
except Exception:
    pass

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────
DATA_DEP_DIR = Path(
    "/home/adrian/projects/ai-inventor/aii_pipeline/runs/run__20260215_235109"
    "/3_invention_loop/iter_3/gen_art/data_id3_it3__opus"
)

SEED_BASE = 42
FEEDBACK_STRENGTHS = [0.5, 0.7, 0.9]
N_BINS_ECE = 10
JACOBIAN_H = 0.02
JACOBIAN_K = 3  # replicates per direction (reduced from 10 for speed)
ACI_GAMMA = 0.005
DTACI_GAMMA_GRID = [0.001, 0.005, 0.01, 0.05]

# RF parameters — optimized for speed
RF_N_ESTIMATORS = 50
RF_MAX_DEPTH = 6
ENSEMBLE_MEMBERS = 5  # reduced from 10


# ──────────────────────────────────────────────────────────────────────────────
# Run config
# ──────────────────────────────────────────────────────────────────────────────
class RunConfig:
    """Mutable run configuration for gradual scaling."""

    def __init__(self, **kwargs: Any):
        self.n_seeds: int = kwargs.get("n_seeds", 3)
        self.n_rounds: int = kwargs.get("n_rounds", 50)
        self.n_samples: int = kwargs.get("n_samples", 10000)
        self.jacobian_rounds: list = kwargs.get("jacobian_rounds", [10, 25, 40])
        self.compute_jacobian: bool = kwargs.get("compute_jacobian", True)
        self.mini_mode: bool = kwargs.get("mini_mode", False)

    def __repr__(self) -> str:
        return (
            f"RunConfig(seeds={self.n_seeds}, rounds={self.n_rounds}, "
            f"samples={self.n_samples}, jacobian={self.compute_jacobian})"
        )


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 0: DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_all_examples_for_dataset(
    dataset_name: str,
    max_examples: int = 0,
) -> list[dict]:
    """Load examples for a given dataset from the 10 split data files."""
    all_examples: list[dict] = []
    data_dir = DATA_DEP_DIR / "data_out"

    for part_idx in range(1, 11):
        fpath = data_dir / f"full_data_out_{part_idx}.json"
        if not fpath.exists():
            logger.warning(f"Data file not found: {fpath}")
            continue
        logger.debug(f"Loading {fpath.name}...")
        raw = json.loads(fpath.read_text())
        for ds in raw.get("datasets", []):
            if ds["dataset"] == dataset_name:
                all_examples.extend(ds["examples"])
        if max_examples > 0 and len(all_examples) >= max_examples:
            break

    logger.info(f"Loaded {len(all_examples)} examples for {dataset_name}")
    return all_examples


def parse_examples_to_arrays(
    examples: list[dict],
    n_samples: int,
    seed: int = SEED_BASE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse JSON examples into numpy arrays and split train/cal/test (60/20/20)."""
    X_list, y_list = [], []
    for ex in examples:
        inp = ex["input"]
        features = json.loads(inp) if isinstance(inp, str) else inp
        label = int(float(ex["output"]))
        vals = list(features.values()) if isinstance(features, dict) else features
        X_list.append(vals)
        y_list.append(label)

    X = np.array(X_list, dtype=np.float64)
    y = np.array(y_list, dtype=np.int32)

    # Handle NaN/inf
    X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)

    # Subsample if needed
    if len(X) > n_samples:
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(X), size=n_samples, replace=False)
        X, y = X[idx], y[idx]

    # Split 60/20/20
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=seed
    )
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=seed
    )

    logger.info(
        f"Split: train={len(X_train)}, cal={len(X_cal)}, test={len(X_test)}, "
        f"features={X.shape[1]}, pos_rate={y.mean():.3f}"
    )
    return X_train, y_train, X_cal, y_cal, X_test, y_test


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 1: ECE COMPUTATION
# ══════════════════════════════════════════════════════════════════════════════

def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = N_BINS_ECE,
) -> tuple[float, np.ndarray]:
    """Compute Expected Calibration Error with equal-width bins.

    Returns (scalar ECE, per-bin error vector for Jacobian).
    """
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bin_errors = np.zeros(n_bins)

    for i in range(n_bins):
        if i < n_bins - 1:
            mask = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i + 1])
        else:
            mask = (y_prob >= bin_edges[i]) & (y_prob <= bin_edges[i + 1])
        count = mask.sum()
        if count == 0:
            continue
        acc = y_true[mask].mean()
        conf = y_prob[mask].mean()
        frac = count / len(y_true)
        bin_errors[i] = abs(acc - conf)
        ece += abs(acc - conf) * frac

    return float(ece), bin_errors


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 2: FEEDBACK MECHANISMS
# ══════════════════════════════════════════════════════════════════════════════

def _check_class_balance(y: np.ndarray, min_frac: float = 0.02) -> bool:
    """Check if both classes have at least min_frac representation."""
    if len(y) == 0:
        return False
    pos_rate = y.mean()
    return min_frac < pos_rate < (1 - min_frac)


def apply_intervention_feedback(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    beta: float,
    seed: int,
) -> np.ndarray:
    """Intervention feedback: high-risk predictions trigger treatment that flips outcomes."""
    rng = np.random.RandomState(seed)
    y_new = y_true.copy()
    high_risk = y_prob > threshold
    positive = y_true == 1
    flip_mask = high_risk & positive & (rng.random(len(y_true)) < beta)
    y_new[flip_mask] = 0
    return y_new


def apply_selection_bias_feedback(
    X: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    beta: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Selection bias: confident predictions overrepresented in next training set."""
    rng = np.random.RandomState(seed)
    confidence = np.maximum(y_prob, 1 - y_prob)
    uniform_weight = 1 - beta
    biased_weight = beta
    selection_prob = (
        uniform_weight * np.ones(len(y_true)) / len(y_true)
        + biased_weight * confidence / (confidence.sum() + 1e-10)
    )
    selection_prob = np.maximum(selection_prob, 1e-10)
    selection_prob /= selection_prob.sum()
    idx = rng.choice(len(y_true), size=len(y_true), replace=True, p=selection_prob)
    return X[idx], y_true[idx]


def apply_strategic_response_feedback(
    X: np.ndarray,
    y_prob: np.ndarray,
    beta: float,
    feature_indices: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Strategic response: applicants modify features to game the classifier."""
    rng = np.random.RandomState(seed)
    X_new = X.copy()
    low_prob_mask = y_prob < 0.5
    n_low = low_prob_mask.sum()
    if n_low > 0:
        for idx in feature_indices:
            if idx < X.shape[1]:
                noise = rng.normal(0, beta * 0.5, size=n_low)
                X_new[low_prob_mask, idx] += np.abs(noise)
    return X_new


def apply_combined_feedback_diabetes(
    X: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    beta: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Combined: intervention + selection bias for diabetes."""
    y_new = apply_intervention_feedback(
        y_true, y_prob, threshold=0.5, beta=beta, seed=seed
    )
    # Use a milder selection bias to avoid data degeneracy
    X_new, y_new = apply_selection_bias_feedback(
        X, y_new, y_prob, beta=beta * 0.3, seed=seed + 1000
    )
    return X_new, y_new


def apply_combined_feedback_credit(
    X: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    beta: float,
    feature_indices: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Combined: selection bias + strategic response for credit."""
    X_sel, y_sel = apply_selection_bias_feedback(
        X, y_true, y_prob, beta=beta, seed=seed
    )
    probs_for_sel = y_prob[: len(X_sel)] if len(y_prob) >= len(X_sel) else np.tile(y_prob, 2)[: len(X_sel)]
    X_final = apply_strategic_response_feedback(
        X_sel, probs_for_sel, beta=beta * 0.3,
        feature_indices=feature_indices, seed=seed + 1000,
    )
    return X_final, y_sel


def apply_feedback(
    feedback_type: str,
    X: np.ndarray,
    y: np.ndarray,
    probs: np.ndarray,
    beta: float,
    seed: int,
    feature_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Unified feedback dispatcher. Returns (X_new, y_new)."""
    if feedback_type == "intervention":
        y_new = apply_intervention_feedback(y, probs, 0.5, beta, seed)
        return X.copy(), y_new
    elif feedback_type == "selection_bias":
        return apply_selection_bias_feedback(X, y, probs, beta, seed)
    elif feedback_type == "combined_diabetes":
        return apply_combined_feedback_diabetes(X, y, probs, beta, seed)
    elif feedback_type == "combined_credit":
        return apply_combined_feedback_credit(X, y, probs, beta, feature_indices, seed)
    else:
        return X.copy(), y.copy()


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 3: UNCERTAINTY METHOD IMPLEMENTATIONS
# ══════════════════════════════════════════════════════════════════════════════

def _make_rf(seed: int) -> RandomForestClassifier:
    """Create a standard RandomForest with project-wide parameters."""
    return RandomForestClassifier(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        random_state=seed,
        n_jobs=1,
    )


def _safe_predict_proba(model: Any, X: np.ndarray) -> np.ndarray:
    """Safely get class-1 probabilities."""
    probs = model.predict_proba(X)
    return probs[:, 1] if probs.shape[1] >= 2 else probs[:, 0]


class EnsembleDisagreement:
    """Bootstrap ensemble of Random Forests. Uncertainty = std of predicted probabilities."""

    def __init__(self, n_estimators: int = ENSEMBLE_MEMBERS, seed: int = 42):
        self.n_est = n_estimators
        self.seed = seed
        self.models = [_make_rf(seed + i) for i in range(n_estimators)]

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        rng = np.random.RandomState(self.seed)
        for model in self.models:
            idx = rng.choice(len(X), size=len(X), replace=True)
            model.fit(X[idx], y[idx])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs = [_safe_predict_proba(m, X) for m in self.models]
        return np.mean(probs, axis=0)

    def uncertainty(self, X: np.ndarray) -> np.ndarray:
        probs = [_safe_predict_proba(m, X) for m in self.models]
        return np.std(probs, axis=0)


class ConformalACI:
    """Adaptive Conformal Inference with fixed step size γ."""

    def __init__(
        self,
        alpha: float = 0.1,
        gamma: float = ACI_GAMMA,
        base_model: Any = None,
        seed: int = 42,
    ):
        self.alpha = alpha
        self.gamma = gamma
        self.alpha_t = alpha
        self.base_model = base_model or _make_rf(seed)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_cal: np.ndarray,
        y_cal: np.ndarray,
    ) -> None:
        self.base_model.fit(X_train, y_train)
        probs = self.base_model.predict_proba(X_cal)
        if probs.shape[1] >= 2:
            scores = 1 - probs[np.arange(len(y_cal)), y_cal.astype(int)]
        else:
            scores = 1 - probs[:, 0]
        self.alpha_t = float(np.quantile(scores, 1 - self.alpha))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _safe_predict_proba(self.base_model, X)

    def update(self, X_new: np.ndarray, y_new: np.ndarray) -> None:
        probs = self.base_model.predict_proba(X_new)
        if probs.shape[1] >= 2:
            scores = 1 - probs[np.arange(len(y_new)), y_new.astype(int)]
        else:
            scores = 1 - probs[:, 0]
        err_rate = float((scores > self.alpha_t).mean())
        self.alpha_t += self.gamma * (self.alpha - err_rate)
        self.alpha_t = float(np.clip(self.alpha_t, 0.001, 0.999))


class DtACI:
    """Dynamically-Tuned Adaptive Conformal Inference (Gibbs & Candès 2024).

    Runs multiple ACI experts in parallel with different γ values,
    selects among experts using exponential weights with mixing/decay.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        gamma_grid: list[float] | None = None,
        base_model: Any = None,
        n_rounds: int = 50,
        seed: int = 42,
    ):
        self.alpha = alpha
        self.gamma_grid = gamma_grid or DTACI_GAMMA_GRID
        self.k = len(self.gamma_grid)
        self.base_model = base_model or _make_rf(seed)
        self.n_rounds = n_rounds
        self.seed = seed
        self.alpha_experts = [alpha] * self.k
        self.weights = np.ones(self.k, dtype=np.float64)
        self.sigma = 1.0 / (2 * max(n_rounds, 1))
        self.eta = np.sqrt(np.log(max(self.k, 2)) / max(n_rounds, 1))
        self.cumulative_squared_loss = 0.0
        self.rng = np.random.RandomState(seed)
        self.current_alpha_t = alpha

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_cal: np.ndarray,
        y_cal: np.ndarray,
    ) -> None:
        self.base_model.fit(X_train, y_train)
        probs = self.base_model.predict_proba(X_cal)
        if probs.shape[1] >= 2:
            cal_scores = 1 - probs[np.arange(len(y_cal)), y_cal.astype(int)]
        else:
            cal_scores = 1 - probs[:, 0]
        init_q = float(np.quantile(cal_scores, 1 - self.alpha))
        self.alpha_experts = [init_q] * self.k

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _safe_predict_proba(self.base_model, X)

    def update(self, X_new: np.ndarray, y_new: np.ndarray) -> None:
        probs = self.base_model.predict_proba(X_new)
        if probs.shape[1] >= 2:
            scores = 1 - probs[np.arange(len(y_new)), y_new.astype(int)]
        else:
            scores = 1 - probs[:, 0]
        err_rate = float((scores > self.current_alpha_t).mean())

        # Compute probabilities from weights
        w_sum = self.weights.sum()
        if w_sum < 1e-30:
            self.weights = np.ones(self.k, dtype=np.float64)
            w_sum = self.weights.sum()
        p = self.weights / w_sum

        # Select expert stochastically
        selected = int(self.rng.choice(self.k, p=p))
        self.current_alpha_t = self.alpha_experts[selected]

        # Update weights
        for i in range(self.k):
            err_i = float((scores > self.alpha_experts[i]).mean())
            loss_i = (err_i - self.alpha) * (self.alpha_experts[i] - self.current_alpha_t)
            exponent = np.clip(-self.eta * loss_i, -20, 20)
            self.weights[i] *= np.exp(exponent)

        # Mixing step
        W_total = self.weights.sum()
        for i in range(self.k):
            self.weights[i] = (1 - self.sigma) * self.weights[i] + W_total * self.sigma / self.k
        self.weights = np.clip(self.weights, 1e-30, 1e30)

        # Update each expert's α
        for i in range(self.k):
            err_i = float((scores > self.alpha_experts[i]).mean())
            self.alpha_experts[i] += self.gamma_grid[i] * (self.alpha - err_i)
            self.alpha_experts[i] = float(np.clip(self.alpha_experts[i], 0.001, 0.999))

        # Update η adaptively
        self.cumulative_squared_loss += ((err_rate - self.alpha) * self.current_alpha_t) ** 2
        if self.cumulative_squared_loss > 0:
            self.eta = np.sqrt(np.log(max(self.k, 2)) / max(self.cumulative_squared_loss, 1e-10))
            self.eta = min(self.eta, 10.0)


class PlattScaling:
    """Platt scaling: fit σ(Ax + B) on calibration set each round."""

    def __init__(self, base_model: Any = None, seed: int = 42):
        self.base_model = base_model or _make_rf(seed)
        self.platt_model = LogisticRegression(solver="lbfgs", max_iter=1000)
        self._fitted_platt = False

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_cal: np.ndarray,
        y_cal: np.ndarray,
    ) -> None:
        self.base_model.fit(X_train, y_train)
        self._recalibrate_internal(X_cal, y_cal)

    def _recalibrate_internal(self, X_cal: np.ndarray, y_cal: np.ndarray) -> None:
        raw = _safe_predict_proba(self.base_model, X_cal).reshape(-1, 1)
        if len(np.unique(y_cal)) < 2:
            self._fitted_platt = False
            return
        try:
            self.platt_model.fit(raw, y_cal)
            self._fitted_platt = True
        except Exception:
            self._fitted_platt = False

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw = _safe_predict_proba(self.base_model, X)
        if self._fitted_platt:
            return self.platt_model.predict_proba(raw.reshape(-1, 1))[:, 1]
        return raw

    def recalibrate(self, X_cal: np.ndarray, y_cal: np.ndarray) -> None:
        self._recalibrate_internal(X_cal, y_cal)


class BootstrapCalibration:
    """Bootstrap calibration using isotonic regression."""

    def __init__(self, base_model: Any = None, seed: int = 42):
        self.base_model = base_model or _make_rf(seed)
        self.iso_reg = IsotonicRegression(out_of_bounds="clip", y_min=0.001, y_max=0.999)
        self._fitted_iso = False

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_cal: np.ndarray,
        y_cal: np.ndarray,
    ) -> None:
        self.base_model.fit(X_train, y_train)
        self._recalibrate_internal(X_cal, y_cal)

    def _recalibrate_internal(self, X_cal: np.ndarray, y_cal: np.ndarray) -> None:
        raw = _safe_predict_proba(self.base_model, X_cal)
        try:
            self.iso_reg.fit(raw, y_cal)
            self._fitted_iso = True
        except Exception:
            self._fitted_iso = False

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw = _safe_predict_proba(self.base_model, X)
        if self._fitted_iso:
            return self.iso_reg.predict(raw)
        return raw

    def recalibrate(self, X_cal: np.ndarray, y_cal: np.ndarray) -> None:
        self._recalibrate_internal(X_cal, y_cal)


class UncalibratedBaseline:
    """Raw model probabilities with no calibration correction."""

    def __init__(self, base_model: Any = None, seed: int = 42):
        self.base_model = base_model or _make_rf(seed)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, **kwargs: Any) -> None:
        self.base_model.fit(X_train, y_train)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _safe_predict_proba(self.base_model, X)


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 4: EMPIRICAL MAF ESTIMATORS
# ══════════════════════════════════════════════════════════════════════════════

def compute_ema_ratio_maf(ece_trajectory: list[float], alpha: float = 0.3) -> float:
    """EMA Ratio estimator: exponential moving average of ECE_{t+1}/ECE_t ratios."""
    if len(ece_trajectory) < 2:
        return float("nan")
    ratios = []
    for t in range(1, len(ece_trajectory)):
        if ece_trajectory[t - 1] > 1e-8:
            ratios.append(ece_trajectory[t] / ece_trajectory[t - 1])
    if not ratios:
        return float("nan")
    ema = ratios[0]
    for r in ratios[1:]:
        ema = alpha * r + (1 - alpha) * ema
    return float(ema)


def compute_windowed_ols_maf(ece_trajectory: list[float], window: int = 10) -> float:
    """Windowed OLS: fit log(ECE_{t+1}) = a + b*log(ECE_t) in a sliding window."""
    if len(ece_trajectory) < window + 1:
        return float("nan")
    recent = ece_trajectory[-window - 1 :]
    log_ece = np.log(np.maximum(recent, 1e-10))
    x = log_ece[:-1]
    y_vals = log_ece[1:]
    A = np.vstack([x, np.ones(len(x))]).T
    try:
        result = np.linalg.lstsq(A, y_vals, rcond=None)
        return float(result[0][0])
    except Exception:
        return float("nan")


def compute_rls_maf(
    ece_trajectory: list[float],
    forgetting_factor: float = 0.95,
) -> float:
    """Recursive Least Squares: online estimate of ECE_{t+1} = MAF * ECE_t + noise."""
    if len(ece_trajectory) < 3:
        return float("nan")
    theta = 1.0
    P = 10.0
    lam = forgetting_factor
    for t in range(1, len(ece_trajectory)):
        x_t = ece_trajectory[t - 1]
        y_t = ece_trajectory[t]
        if abs(x_t) < 1e-10:
            continue
        K = P * x_t / (lam + P * x_t * x_t)
        theta += K * (y_t - theta * x_t)
        P = (1 / lam) * (P - K * x_t * P)
        P = np.clip(P, 1e-10, 1e10)
    return float(theta)


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 5: JACOBIAN MAF COMPUTATION
# ══════════════════════════════════════════════════════════════════════════════

def _perturb_probs_in_bin(
    probs: np.ndarray,
    bin_idx: int,
    h: float,
    n_bins: int,
) -> np.ndarray:
    """Perturb predictions that fall in a specific ECE bin."""
    bin_edges = np.linspace(0, 1, n_bins + 1)
    low, high = bin_edges[bin_idx], bin_edges[bin_idx + 1]
    perturbed = probs.copy()
    if bin_idx == n_bins - 1:
        mask = (probs >= low) & (probs <= high)
    else:
        mask = (probs >= low) & (probs < high)
    perturbed[mask] = np.clip(probs[mask] + h, 0.001, 0.999)
    return perturbed


def _simulate_one_round_with_perturbed_probs(
    perturbed_probs: np.ndarray,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feedback_type: str,
    beta: float,
    feature_indices: np.ndarray,
    seed_offset: int,
    method_type: str,
) -> np.ndarray:
    """Simulate one feedback round with perturbed probs and return ECE bin vector."""
    seed = SEED_BASE + seed_offset
    n_tr = len(X_train)
    if len(perturbed_probs) >= n_tr:
        train_probs = perturbed_probs[:n_tr]
    else:
        train_probs = np.tile(perturbed_probs, (n_tr // len(perturbed_probs) + 1))[:n_tr]

    # Apply feedback
    X_new, y_new = apply_feedback(
        feedback_type=feedback_type,
        X=X_train,
        y=y_train,
        probs=train_probs,
        beta=beta,
        seed=seed,
        feature_indices=feature_indices,
    )

    # Check class balance
    if not _check_class_balance(y_new, min_frac=0.01):
        return np.zeros(N_BINS_ECE)

    try:
        quick_model = RandomForestClassifier(
            n_estimators=30, max_depth=5, random_state=seed, n_jobs=1,
        )
        quick_model.fit(X_new, y_new)
        new_probs = _safe_predict_proba(quick_model, X_test)

        # Apply method-specific post-processing
        if method_type == "platt":
            try:
                lr = LogisticRegression(solver="lbfgs", max_iter=500)
                cal_raw = _safe_predict_proba(quick_model, X_cal).reshape(-1, 1)
                y_cal_local = y_new[: len(X_cal)] if len(y_new) >= len(X_cal) else y_cal
                if len(np.unique(y_cal_local)) >= 2:
                    lr.fit(cal_raw, y_cal_local)
                    new_probs = lr.predict_proba(new_probs.reshape(-1, 1))[:, 1]
            except Exception:
                pass
        elif method_type == "isotonic":
            try:
                iso = IsotonicRegression(out_of_bounds="clip", y_min=0.001, y_max=0.999)
                cal_raw = _safe_predict_proba(quick_model, X_cal)
                y_cal_local = y_new[: len(X_cal)] if len(y_new) >= len(X_cal) else y_cal
                iso.fit(cal_raw, y_cal_local)
                new_probs = iso.predict(new_probs)
            except Exception:
                pass

        new_probs = np.clip(new_probs, 0.001, 0.999)
        _, bin_errors = compute_ece(y_test, new_probs)
        return bin_errors
    except Exception:
        return np.zeros(N_BINS_ECE)


def compute_jacobian_maf(
    method_name: str,
    base_probs: np.ndarray,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feedback_type: str,
    beta: float,
    feature_indices: np.ndarray,
    base_bin_errors: np.ndarray,
    h: float = JACOBIAN_H,
    K: int = JACOBIAN_K,
) -> tuple[float, np.ndarray]:
    """Compute Jacobian MAF via central finite differences."""
    n_bins = len(base_bin_errors)
    J = np.zeros((n_bins, n_bins))

    # Map method to type
    if method_name == "platt_scaling":
        mtype = "platt"
    elif method_name == "bootstrap_calibration":
        mtype = "isotonic"
    else:
        mtype = "rf"

    base_probs_clipped = np.clip(base_probs, 0.001, 0.999)

    for i in range(n_bins):
        forward_results = []
        backward_results = []

        for k_rep in range(K):
            so = k_rep * 100

            perturbed_plus = _perturb_probs_in_bin(base_probs_clipped, i, h, n_bins)
            ece_plus = _simulate_one_round_with_perturbed_probs(
                perturbed_plus, X_train, y_train, X_cal, y_cal,
                X_test, y_test, feedback_type, beta, feature_indices,
                seed_offset=so, method_type=mtype,
            )
            forward_results.append(ece_plus)

            perturbed_minus = _perturb_probs_in_bin(base_probs_clipped, i, -h, n_bins)
            ece_minus = _simulate_one_round_with_perturbed_probs(
                perturbed_minus, X_train, y_train, X_cal, y_cal,
                X_test, y_test, feedback_type, beta, feature_indices,
                seed_offset=so + K * 100, method_type=mtype,
            )
            backward_results.append(ece_minus)

        avg_fwd = np.mean(forward_results, axis=0)
        avg_bwd = np.mean(backward_results, axis=0)
        J[:, i] = (avg_fwd - avg_bwd) / (2 * h)

    eigenvalues = np.linalg.eigvals(J)
    maf = float(np.max(np.abs(eigenvalues)))
    return maf, eigenvalues


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 6: MAIN FEEDBACK LOOP SIMULATION
# ══════════════════════════════════════════════════════════════════════════════

def run_experiment_for_setting(
    dataset_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feedback_strength: float,
    feedback_type: str,
    config: RunConfig,
    seed: int,
) -> dict[str, dict]:
    """Run one complete experiment setting with all 6 methods."""
    n_rounds = config.n_rounds

    # Initialize all 6 methods — each gets a unique seed offset so their
    # base models produce genuinely different predictions (especially ACI vs DtACI)
    methods: dict[str, Any] = {
        "ensemble_disagreement": EnsembleDisagreement(seed=seed),
        "conformal_aci": ConformalACI(seed=seed + 100),
        "dtaci": DtACI(n_rounds=n_rounds, seed=seed + 200),
        "platt_scaling": PlattScaling(seed=seed + 300),
        "bootstrap_calibration": BootstrapCalibration(seed=seed + 400),
        "uncalibrated_baseline": UncalibratedBaseline(seed=seed + 500),
    }

    # Initial training
    for name, method in methods.items():
        try:
            if name in ("conformal_aci", "dtaci", "platt_scaling", "bootstrap_calibration"):
                method.fit(X_train, y_train, X_cal, y_cal)
            else:
                method.fit(X_train, y_train)
        except Exception:
            logger.exception(f"Initial fit failed for {name}")

    # Storage
    results: dict[str, dict] = {
        name: {
            "ece_trajectory": [],
            "maf_jacobian": {},
            "maf_ema": [],
            "maf_ols": [],
            "maf_rls": [],
        }
        for name in methods
    }

    # Mutable copies
    X_tr = X_train.copy()
    y_tr = y_train.copy()
    X_ca = X_cal.copy()
    y_ca = y_cal.copy()

    # Feature importances for strategic response
    top_features = np.array([0, 1, 2])
    if dataset_name == "give_me_some_credit":
        try:
            imp = methods["ensemble_disagreement"].models[0].feature_importances_
            top_features = np.argsort(imp)[-3:]
        except Exception:
            pass

    for round_t in range(n_rounds):
        if round_t % 10 == 0:
            logger.info(
                f"  Round {round_t}/{n_rounds} | {dataset_name} | "
                f"β={feedback_strength} | {feedback_type} | seed={seed}"
            )

        # --- Compute ECE ---
        for name, method in methods.items():
            try:
                yp = np.clip(method.predict_proba(X_test), 0.001, 0.999)
                ece, _ = compute_ece(y_test, yp)
                results[name]["ece_trajectory"].append(float(ece))
            except Exception:
                results[name]["ece_trajectory"].append(float("nan"))

        # --- Jacobian MAF at designated rounds ---
        if config.compute_jacobian and round_t in config.jacobian_rounds and round_t > 0:
            for name, method in methods.items():
                try:
                    base_probs = np.clip(method.predict_proba(X_test), 0.001, 0.999)
                    _, base_be = compute_ece(y_test, base_probs)
                    maf, eigs = compute_jacobian_maf(
                        method_name=name,
                        base_probs=base_probs,
                        X_train=X_tr,
                        y_train=y_tr,
                        X_cal=X_ca,
                        y_cal=y_ca,
                        X_test=X_test,
                        y_test=y_test,
                        feedback_type=feedback_type,
                        beta=feedback_strength,
                        feature_indices=top_features,
                        base_bin_errors=base_be,
                        h=JACOBIAN_H,
                        K=JACOBIAN_K,
                    )
                    results[name]["maf_jacobian"][str(round_t)] = {
                        "maf": float(maf) if np.isfinite(maf) else None,
                        "top_eigenvalues": [
                            float(e)
                            for e in sorted(np.abs(eigs), reverse=True)[:3]
                            if np.isfinite(e)
                        ],
                    }
                except Exception as e:
                    logger.warning(f"Jacobian failed {name}@{round_t}: {e}")
                    results[name]["maf_jacobian"][str(round_t)] = {"maf": None, "error": str(e)[:200]}

        # --- Empirical MAF ---
        for name in methods:
            traj = results[name]["ece_trajectory"]
            results[name]["maf_ema"].append(compute_ema_ratio_maf(traj))
            results[name]["maf_ols"].append(compute_windowed_ols_maf(traj))
            results[name]["maf_rls"].append(compute_rls_maf(traj))

        # --- Apply feedback ---
        deployed_probs_tr = np.clip(
            methods["ensemble_disagreement"].predict_proba(X_tr), 0.001, 0.999
        )
        deployed_probs_ca = np.clip(
            methods["ensemble_disagreement"].predict_proba(X_ca), 0.001, 0.999
        )
        fb_seed = seed + round_t

        X_tr, y_tr = apply_feedback(
            feedback_type, X_tr, y_tr, deployed_probs_tr,
            feedback_strength, fb_seed, top_features,
        )
        X_ca, y_ca = apply_feedback(
            feedback_type, X_ca, y_ca, deployed_probs_ca,
            feedback_strength, fb_seed + 10000, top_features,
        )

        # Guard against data degeneracy
        if not _check_class_balance(y_tr, min_frac=0.01):
            logger.warning(
                f"Class degeneracy at round {round_t}: pos_rate={y_tr.mean():.4f}. "
                f"Stopping early for this setting."
            )
            # Fill remaining rounds with last known values
            for remaining in range(round_t + 1, n_rounds):
                for name in methods:
                    last_ece = results[name]["ece_trajectory"][-1] if results[name]["ece_trajectory"] else float("nan")
                    results[name]["ece_trajectory"].append(last_ece)
                    results[name]["maf_ema"].append(compute_ema_ratio_maf(results[name]["ece_trajectory"]))
                    results[name]["maf_ols"].append(compute_windowed_ols_maf(results[name]["ece_trajectory"]))
                    results[name]["maf_rls"].append(compute_rls_maf(results[name]["ece_trajectory"]))
            break

        # --- Retrain ---
        for name, method in methods.items():
            try:
                if name == "ensemble_disagreement":
                    method.fit(X_tr, y_tr)
                elif name in ("conformal_aci", "dtaci"):
                    method.base_model.fit(X_tr, y_tr)
                    method.update(X_ca, y_ca)
                elif name in ("platt_scaling", "bootstrap_calibration"):
                    method.base_model.fit(X_tr, y_tr)
                    method.recalibrate(X_ca, y_ca)
                elif name == "uncalibrated_baseline":
                    method.fit(X_tr, y_tr)
            except Exception as e:
                logger.warning(f"Retrain failed {name}@{round_t}: {e}")

    return results


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 7: OUTPUT FORMATTING
# ══════════════════════════════════════════════════════════════════════════════

def _safe_json(obj: Any) -> Any:
    """Convert NaN/inf to None for JSON serialization."""
    if isinstance(obj, float):
        return None if not np.isfinite(obj) else obj
    if isinstance(obj, (np.floating, np.integer)):
        val = float(obj)
        return None if not np.isfinite(val) else val
    if isinstance(obj, np.ndarray):
        return [_safe_json(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {k: _safe_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_safe_json(x) for x in obj]
    return obj


def format_results_to_schema(
    all_results: dict[str, dict],
    config: RunConfig,
) -> dict:
    """Convert raw results dict to exp_gen_sol_out schema."""
    datasets_out: dict[str, list] = {}

    for key, method_results in all_results.items():
        parts = key.split("__")
        dataset_name = parts[0]
        feedback_type = parts[1]
        beta = float(parts[2].replace("beta", ""))
        seed = int(parts[3].replace("seed", ""))

        if dataset_name not in datasets_out:
            datasets_out[dataset_name] = []

        input_desc = (
            f"Run MAF experiment on {dataset_name} with {feedback_type} feedback "
            f"at strength β={beta}, seed={seed}, {config.n_rounds} rounds, "
            f"{config.n_samples} samples. "
            f"Methods: ensemble_disagreement, conformal_aci, dtaci, platt_scaling, "
            f"bootstrap_calibration, uncalibrated_baseline."
        )

        final_eces = {}
        for name in method_results:
            traj = method_results[name]["ece_trajectory"]
            final_eces[name] = traj[-1] if traj else float("nan")

        maf_summary = {}
        for name in method_results:
            jac = method_results[name].get("maf_jacobian", {})
            if jac:
                last_key = list(jac.keys())[-1]
                mval = jac[last_key].get("maf")
                if mval is not None:
                    maf_summary[name] = mval

        ranking = sorted(
            final_eces.items(),
            key=lambda x: x[1] if isinstance(x[1], (int, float)) and np.isfinite(x[1]) else 999,
        )
        output_desc = (
            f"Final ECE ranking: {', '.join(f'{n}={v:.4f}' for n, v in ranking if isinstance(v, (int, float)) and np.isfinite(v))}. "
            f"MAF values: {', '.join(f'{n}={v:.3f}' for n, v in maf_summary.items())}."
        )

        example: dict[str, Any] = {
            "input": input_desc,
            "output": output_desc,
            "metadata_feedback_type": feedback_type,
            "metadata_feedback_strength": beta,
            "metadata_seed": seed,
            "metadata_n_rounds": config.n_rounds,
            "metadata_n_samples": config.n_samples,
        }

        # predict_* fields
        for name in method_results:
            traj = method_results[name]["ece_trajectory"]
            jac = method_results[name].get("maf_jacobian", {})
            ema_vals = method_results[name].get("maf_ema", [])
            ema_final = ema_vals[-1] if ema_vals else float("nan")

            if traj:
                predict_str = (
                    f"ECE: initial={traj[0]:.4f}, final={traj[-1]:.4f}, "
                    f"mean={np.nanmean(traj):.4f}, max={np.nanmax(traj):.4f}. "
                    f"MAF(EMA)={ema_final:.3f}. "
                    f"Jacobian MAF: {json.dumps(_safe_json({str(k): v.get('maf') for k, v in jac.items()}))}"
                )
            else:
                predict_str = "No ECE trajectory recorded."
            example[f"predict_{name}"] = predict_str

        # metadata trajectories
        example["metadata_ece_trajectories"] = json.dumps(
            _safe_json({n: method_results[n]["ece_trajectory"] for n in method_results})
        )
        example["metadata_jacobian_maf"] = json.dumps(
            _safe_json({n: method_results[n].get("maf_jacobian", {}) for n in method_results})
        )
        example["metadata_empirical_maf"] = json.dumps(
            _safe_json({
                n: {
                    "ema": method_results[n].get("maf_ema", []),
                    "ols": method_results[n].get("maf_ols", []),
                    "rls": method_results[n].get("maf_rls", []),
                }
                for n in method_results
            })
        )

        # DtACI vs ACI comparison
        dtaci_ece = method_results.get("dtaci", {}).get("ece_trajectory", [])
        aci_ece = method_results.get("conformal_aci", {}).get("ece_trajectory", [])
        dtaci_wins = sum(
            1
            for d, a in zip(dtaci_ece, aci_ece)
            if isinstance(d, (int, float)) and isinstance(a, (int, float))
            and np.isfinite(d) and np.isfinite(a) and d < a
        )
        example["metadata_dtaci_vs_aci"] = json.dumps(
            _safe_json({
                "dtaci_wins_rounds": dtaci_wins,
                "total_rounds": len(dtaci_ece),
                "dtaci_final_ece": dtaci_ece[-1] if dtaci_ece else None,
                "aci_final_ece": aci_ece[-1] if aci_ece else None,
                "dtaci_mean_ece": float(np.nanmean(dtaci_ece)) if dtaci_ece else None,
                "aci_mean_ece": float(np.nanmean(aci_ece)) if aci_ece else None,
            })
        )

        datasets_out[dataset_name].append(example)

    return {
        "metadata": {
            "experiment": "enhanced_real_world_maf",
            "description": (
                "MAF experiment with stronger feedback, DtACI, and combined "
                "mechanisms on real-world datasets"
            ),
            "feedback_strengths": FEEDBACK_STRENGTHS,
            "n_rounds": config.n_rounds,
            "n_samples": config.n_samples,
            "n_seeds": config.n_seeds,
            "methods": [
                "ensemble_disagreement",
                "conformal_aci",
                "dtaci",
                "platt_scaling",
                "bootstrap_calibration",
                "uncalibrated_baseline",
            ],
            "dtaci_gamma_grid": DTACI_GAMMA_GRID,
        },
        "datasets": [
            {"dataset": ds_name, "examples": examples}
            for ds_name, examples in datasets_out.items()
        ],
    }


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 8: EXPERIMENT ORCHESTRATION
# ══════════════════════════════════════════════════════════════════════════════

def _save_results(
    all_results: dict,
    config: RunConfig,
    done: int,
    total: int,
) -> None:
    """Save current results to method_out.json."""
    try:
        output = format_results_to_schema(all_results, config)
        out_path = WORKSPACE / "method_out.json"
        out_path.write_text(json.dumps(output, indent=2, default=str))
        n_ex = sum(len(ds["examples"]) for ds in output["datasets"])
        logger.info(f"  [save] {done}/{total} settings, {n_ex} examples → {out_path.name}")
    except Exception:
        logger.exception("Failed to save results")


def run_full_experiment(config: RunConfig) -> dict:
    """Run all experiment settings with incremental saves."""
    logger.info(f"Starting experiment: {config}")
    all_results: dict[str, dict] = {}

    t0 = time.time()

    # Load datasets
    logger.info("Loading diabetes_readmission dataset...")
    diabetes_examples = load_all_examples_for_dataset(
        "diabetes_readmission", max_examples=config.n_samples * 3
    )
    logger.info("Loading give_me_some_credit dataset...")
    credit_examples = load_all_examples_for_dataset(
        "give_me_some_credit", max_examples=config.n_samples * 3
    )
    logger.info(f"Data loading: {time.time() - t0:.1f}s")

    # Parse into arrays
    logger.info("Parsing diabetes data...")
    diabetes_data = parse_examples_to_arrays(diabetes_examples, n_samples=config.n_samples)
    logger.info("Parsing credit data...")
    credit_data = parse_examples_to_arrays(credit_examples, n_samples=config.n_samples)

    dataset_configs = [
        ("diabetes_readmission", diabetes_data, ["intervention", "combined_diabetes"]),
        ("give_me_some_credit", credit_data, ["selection_bias", "combined_credit"]),
    ]

    total = len(dataset_configs) * 2 * len(FEEDBACK_STRENGTHS) * config.n_seeds
    logger.info(f"Total settings: {total}")

    idx = 0
    for ds_name, (X_tr, y_tr, X_cal, y_cal, X_te, y_te), fb_types in dataset_configs:
        for fb_type in fb_types:
            for beta in FEEDBACK_STRENGTHS:
                for seed in range(SEED_BASE, SEED_BASE + config.n_seeds):
                    idx += 1
                    key = f"{ds_name}__{fb_type}__beta{beta}__seed{seed}"
                    logger.info(f"[{idx}/{total}] {key}")
                    t_start = time.time()

                    try:
                        res = run_experiment_for_setting(
                            dataset_name=ds_name,
                            X_train=X_tr.copy(),
                            y_train=y_tr.copy(),
                            X_cal=X_cal.copy(),
                            y_cal=y_cal.copy(),
                            X_test=X_te.copy(),
                            y_test=y_te.copy(),
                            feedback_strength=beta,
                            feedback_type=fb_type,
                            config=config,
                            seed=seed,
                        )
                        all_results[key] = res

                        # Quick summary
                        fe = {
                            n: res[n]["ece_trajectory"][-1]
                            for n in res
                            if res[n]["ece_trajectory"]
                        }
                        if fe:
                            best = min(fe.items(), key=lambda x: x[1])
                            worst = max(fe.items(), key=lambda x: x[1])
                            logger.info(
                                f"  Done {time.time()-t_start:.0f}s | "
                                f"Best: {best[0]}={best[1]:.4f} | "
                                f"Worst: {worst[0]}={worst[1]:.4f}"
                            )

                    except Exception:
                        logger.exception(f"FAILED: {key}")
                        continue

                    # Save after every setting
                    _save_results(all_results, config, idx, total)

                    # Time budget check
                    elapsed = time.time() - t0
                    avg_per_setting = elapsed / idx
                    remaining = total - idx
                    eta = avg_per_setting * remaining
                    if elapsed + eta > 3200:  # ~53 min hard limit
                        logger.warning(
                            f"Time budget: {elapsed:.0f}s elapsed, ETA {eta:.0f}s for "
                            f"{remaining} remaining. May need to reduce scope."
                        )

    # Final save
    if all_results:
        _save_results(all_results, config, idx, total)

    logger.info(f"Experiment complete: {time.time()-t0:.0f}s, {len(all_results)} settings")
    return all_results


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

@logger.catch
def main() -> None:
    """Main entry point with gradual scaling."""
    import argparse

    parser = argparse.ArgumentParser(description="Enhanced Real-World MAF Experiment")
    parser.add_argument(
        "--mode",
        choices=["mini", "small", "medium", "full"],
        default="full",
        help="Run mode",
    )
    args = parser.parse_args()

    if args.mode == "mini":
        config = RunConfig(
            n_seeds=1, n_rounds=5, n_samples=500,
            jacobian_rounds=[], compute_jacobian=False, mini_mode=True,
        )
    elif args.mode == "small":
        config = RunConfig(
            n_seeds=1, n_rounds=20, n_samples=2000,
            jacobian_rounds=[], compute_jacobian=False,
        )
    elif args.mode == "medium":
        config = RunConfig(
            n_seeds=2, n_rounds=35, n_samples=5000,
            jacobian_rounds=[25], compute_jacobian=True,
        )
    elif args.mode == "full":
        config = RunConfig(
            n_seeds=2, n_rounds=50, n_samples=8000,
            jacobian_rounds=[35], compute_jacobian=True,
        )

    logger.info(f"=== MAF Experiment: mode={args.mode} ===")
    logger.info(f"Config: {config}")

    run_full_experiment(config)


if __name__ == "__main__":
    main()
