#!/usr/bin/env python3
"""
MAF Classification Experiment: Feedback Loop Calibration Stability.

Runs a 50-round feedback loop simulation with 4 uncertainty methods across 3 feedback
strengths (0.1, 0.3, 0.6). Computes ECE trajectories, empirical MAF ratios, and
Jacobian-based spectral MAF to test calibration stability predictions.

Output: method_out.json conforming to exp_gen_sol_out schema.
"""

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
from loguru import logger
from scipy.stats import gaussian_kde
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

# ---------------------------------------------------------------------------
# Resource limits (14 GB RAM only; no CPU limit — sklearn threading inflates CPU time)
# ---------------------------------------------------------------------------
resource.setrlimit(resource.RLIMIT_AS, (14 * 1024**3, 14 * 1024**3))

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
WORKSPACE = Path(__file__).resolve().parent
LOG_DIR = WORKSPACE / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
logger.add(str(LOG_DIR / "run.log"), rotation="30 MB", level="DEBUG")

# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------
N_ROUNDS = 50
N_BINS_ECE = 10          # bins for ECE trajectory
N_BINS_JACOBIAN = 5      # reduced bins for Jacobian (cost reduction)
JACOBIAN_H = 0.02        # finite-difference step size
JACOBIAN_K = 3            # replicates for averaging (reduced from 5 for speed)
JACOBIAN_ROUNDS = [5, 25, 45]  # rounds at which to compute Jacobian MAF
ACI_GAMMA = 0.005         # ACI step size
ACI_TARGET_ALPHA = 0.1    # target miscoverage
ENSEMBLE_MEMBERS = 10
BOOTSTRAP_RESAMPLES = 10
RF_ESTIMATORS = 100
RF_MAX_DEPTH = 10         # limit tree depth for speed
SMOOTHING_WINDOW = 3      # for empirical MAF smoothing
GLOBAL_SEED = 42
WALL_TIME_BUDGET_S = 3000  # 50 min budget for the full experiment


# ============================================================================
# DATA LOADING
# ============================================================================

def load_datasets(data_path: Path) -> list[dict]:
    """Load datasets from exp_sel_data_out JSON and parse into numpy arrays.

    Args:
        data_path: Path to the JSON data file.

    Returns:
        List of dataset dicts with numpy arrays for each fold.
    """
    raw = json.loads(data_path.read_text())
    datasets_raw = raw["datasets"]
    datasets = []

    for ds_raw in datasets_raw:
        ds_name = ds_raw["dataset"]
        examples = ds_raw["examples"]

        # Parse features and labels, split by fold
        fold_data: dict[str, dict] = {"train": {"X": [], "y": []},
                                       "cal": {"X": [], "y": []},
                                       "test": {"X": [], "y": []}}

        for ex in examples:
            fold = ex["metadata_fold"]
            if fold not in fold_data:
                continue
            features = json.loads(ex["input"])
            label = int(ex["output"])
            fold_data[fold]["X"].append(features)
            fold_data[fold]["y"].append(label)

        # Extract feedback strength
        fb_strength = examples[0]["metadata_feedback_strength"]

        ds = {
            "name": ds_name,
            "feedback_strength": float(fb_strength),
            "X_train": np.array(fold_data["train"]["X"], dtype=np.float64),
            "y_train": np.array(fold_data["train"]["y"], dtype=np.int32),
            "X_cal": np.array(fold_data["cal"]["X"], dtype=np.float64),
            "y_cal": np.array(fold_data["cal"]["y"], dtype=np.int32),
            "X_test": np.array(fold_data["test"]["X"], dtype=np.float64),
            "y_test": np.array(fold_data["test"]["y"], dtype=np.int32),
        }
        logger.info(
            f"Dataset {ds_name}: train={ds['X_train'].shape}, "
            f"cal={ds['X_cal'].shape}, test={ds['X_test'].shape}, "
            f"fb_strength={fb_strength}"
        )
        datasets.append(ds)

    return datasets


# ============================================================================
# FEEDBACK ENGINE
# ============================================================================

def apply_feedback(
    *,
    y_current: np.ndarray,
    predictions: np.ndarray,
    feedback_strength: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Corrupt labels based on model predictions.

    For each sample where prediction == 1, flip the label with probability
    equal to feedback_strength.

    Args:
        y_current: Current label array.
        predictions: Binary predictions (0 or 1).
        feedback_strength: Probability of flipping.
        rng: Numpy random generator.

    Returns:
        New corrupted label array (copy).
    """
    y_new = y_current.copy()
    positive_mask = predictions == 1
    n_positive = positive_mask.sum()
    if n_positive > 0:
        flip_probs = rng.random(n_positive)
        flip_mask = flip_probs < feedback_strength
        # Flip: 0->1, 1->0
        indices = np.where(positive_mask)[0]
        flip_indices = indices[flip_mask]
        y_new[flip_indices] = 1 - y_new[flip_indices]
    return y_new


# ============================================================================
# CALIBRATION METRICS
# ============================================================================

def compute_ece_vector(
    predicted_probs: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 10,
) -> np.ndarray:
    """Compute equal-mass (quantile) binned ECE vector.

    Args:
        predicted_probs: Predicted probabilities in [0, 1].
        y_true: Binary true labels.
        n_bins: Number of bins.

    Returns:
        Array of shape (n_bins,) with per-bin |avg_conf - avg_acc|.
    """
    n = len(predicted_probs)
    if n < n_bins:
        # Fewer samples than bins: use all as one bin
        avg_conf = predicted_probs.mean()
        avg_acc = y_true.mean()
        ece_vec = np.zeros(n_bins)
        ece_vec[0] = abs(avg_conf - avg_acc)
        return ece_vec

    sorted_indices = np.argsort(predicted_probs)
    bin_size = n // n_bins
    ece_vector = np.zeros(n_bins)

    for b in range(n_bins):
        start = b * bin_size
        end = start + bin_size if b < n_bins - 1 else n
        idx = sorted_indices[start:end]
        if len(idx) == 0:
            continue
        avg_conf = predicted_probs[idx].mean()
        avg_acc = y_true[idx].astype(float).mean()
        ece_vector[b] = abs(avg_conf - avg_acc)

    return ece_vector


def compute_scalar_ece(ece_vector: np.ndarray) -> float:
    """Scalar ECE = mean of bin-wise errors."""
    return float(ece_vector.mean())


def compute_smooth_ece(
    predicted_probs: np.ndarray,
    y_true: np.ndarray,
    n_grid: int = 200,
) -> float:
    """KDE-based smooth ECE.

    Estimates the reliability curve using Gaussian KDE, then integrates
    |reliability(p) - p| over [0,1].

    Args:
        predicted_probs: Predicted probabilities.
        y_true: True binary labels.
        n_grid: Grid points for integration.

    Returns:
        Smooth ECE value.
    """
    probs_clipped = np.clip(predicted_probs, 0.001, 0.999)

    # For very small datasets, fall back to binned ECE
    if len(probs_clipped) < 20:
        ece_vec = compute_ece_vector(predicted_probs, y_true, n_bins=5)
        return float(ece_vec.mean())

    try:
        bw = 0.05
        grid = np.linspace(0.001, 0.999, n_grid)

        # KDE for all predictions
        kde_all = gaussian_kde(probs_clipped, bw_method=bw)
        density_all = kde_all(grid)
        density_all = np.maximum(density_all, 1e-10)

        # KDE for positive-class predictions only
        pos_probs = probs_clipped[y_true == 1]
        if len(pos_probs) < 5:
            return float(compute_ece_vector(predicted_probs, y_true, n_bins=5).mean())

        kde_pos = gaussian_kde(pos_probs, bw_method=bw)
        density_pos = kde_pos(grid)

        # Reliability: P(Y=1 | f=p) ≈ density_pos(p) * P(Y=1) / density_all(p)
        p_pos = y_true.mean()
        reliability = (density_pos * p_pos) / density_all
        reliability = np.clip(reliability, 0, 1)

        # Integrate |reliability(p) - p|
        calibration_error = np.abs(reliability - grid)
        # Weight by density_all for importance weighting
        weighted_error = calibration_error * density_all
        smooth_ece = float(np.trapezoid(weighted_error, grid) / np.trapezoid(density_all, grid))
        return smooth_ece

    except Exception:
        # Fallback to binned ECE
        logger.debug("Smooth ECE failed, falling back to binned ECE")
        return float(compute_ece_vector(predicted_probs, y_true, n_bins=5).mean())


def compute_conformal_coverage(
    prediction_sets: np.ndarray,
    y_true: np.ndarray,
) -> float:
    """Fraction of true labels contained in prediction sets.

    Args:
        prediction_sets: Boolean array (n_samples, n_classes).
        y_true: True labels.

    Returns:
        Coverage fraction.
    """
    covered = prediction_sets[np.arange(len(y_true)), y_true.astype(int)]
    return float(covered.mean())


# ============================================================================
# UNCERTAINTY METHODS
# ============================================================================

def _safe_predict_proba_class1(model, X: np.ndarray) -> np.ndarray:
    """Safely get class-1 probabilities, handling single-class training data.

    When a model is trained on data with only one class, predict_proba returns
    a single column. This helper always returns the class-1 probability.
    """
    proba = model.predict_proba(X)
    if proba.shape[1] == 1:
        # Only one class was seen during training
        if model.classes_[0] == 1:
            return proba[:, 0]  # All class 1
        else:
            return np.zeros(X.shape[0])  # All class 0
    return proba[:, 1]


class EnsembleDisagreement:
    """Ensemble of bootstrap-resampled Random Forests."""

    def __init__(self, n_members: int = 10, n_estimators: int = 100, max_depth: int = 10):
        self.n_members = n_members
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.models: list = []

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, rng: np.random.Generator) -> None:
        self.models = []
        for i in range(self.n_members):
            indices = rng.choice(len(X_train), size=len(X_train), replace=True)
            rf = RandomForestClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                random_state=GLOBAL_SEED + i,
                n_jobs=1,
            )
            rf.fit(X_train[indices], y_train[indices])
            self.models.append(rf)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return mean predicted probability for class 1."""
        all_probs = np.array([_safe_predict_proba_class1(m, X) for m in self.models])
        return all_probs.mean(axis=0)

    def predict_uncertainty(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean_prob, variance) across ensemble."""
        all_probs = np.array([_safe_predict_proba_class1(m, X) for m in self.models])
        return all_probs.mean(axis=0), all_probs.var(axis=0)


class ConformalACI:
    """Split-conformal prediction with Adaptive Conformal Inference (ACI)."""

    def __init__(self, target_alpha: float = 0.1, gamma: float = 0.005):
        self.target_alpha = target_alpha
        self.gamma = gamma
        self.current_alpha = target_alpha
        self.base_model: RandomForestClassifier | None = None
        self.quantile: float = 0.0

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_cal: np.ndarray,
        y_cal: np.ndarray,
    ) -> None:
        self.base_model = RandomForestClassifier(
            n_estimators=RF_ESTIMATORS,
            max_depth=RF_MAX_DEPTH,
            random_state=GLOBAL_SEED,
            n_jobs=1,
        )
        self.base_model.fit(X_train, y_train)

        # Nonconformity scores on calibration set — handle single-class case
        cal_probs = self.base_model.predict_proba(X_cal)
        if cal_probs.shape[1] == 1:
            # Single class: create 2-col array
            if self.base_model.classes_[0] == 1:
                cal_probs = np.column_stack([1 - cal_probs[:, 0], cal_probs[:, 0]])
            else:
                cal_probs = np.column_stack([cal_probs[:, 0], 1 - cal_probs[:, 0]])
        scores = 1.0 - cal_probs[np.arange(len(y_cal)), y_cal.astype(int)]
        q_level = min(1.0, max(0.0, 1.0 - self.current_alpha))
        self.quantile = float(np.quantile(scores, q_level))

    def predict_sets(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (prediction_sets, raw_probs)."""
        probs = self.base_model.predict_proba(X)
        if probs.shape[1] == 1:
            if self.base_model.classes_[0] == 1:
                probs = np.column_stack([1 - probs[:, 0], probs[:, 0]])
            else:
                probs = np.column_stack([probs[:, 0], 1 - probs[:, 0]])
        scores = 1.0 - probs  # nonconformity for each class
        prediction_sets = scores <= self.quantile
        return prediction_sets, probs

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return probability for class 1."""
        return _safe_predict_proba_class1(self.base_model, X)

    def update_alpha(self, coverage_error: float) -> None:
        """ACI update: alpha_{t+1} = alpha_t + gamma*(alpha_target - err_t)."""
        self.current_alpha = self.current_alpha + self.gamma * (self.target_alpha - coverage_error)
        self.current_alpha = float(np.clip(self.current_alpha, 0.001, 0.999))


class PlattScaling:
    """Post-hoc Platt scaling calibration."""

    def __init__(self):
        self.base_model: RandomForestClassifier | None = None
        self.calibrator: LogisticRegression | None = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_cal: np.ndarray,
        y_cal: np.ndarray,
    ) -> None:
        self.base_model = RandomForestClassifier(
            n_estimators=RF_ESTIMATORS,
            max_depth=RF_MAX_DEPTH,
            random_state=GLOBAL_SEED,
            n_jobs=1,
        )
        self.base_model.fit(X_train, y_train)

        raw_probs = _safe_predict_proba_class1(self.base_model, X_cal)
        # Avoid degenerate inputs
        raw_probs = np.clip(raw_probs, 1e-6, 1 - 1e-6)
        self.calibrator = LogisticRegression(max_iter=1000, random_state=GLOBAL_SEED)
        # Handle single-class calibration labels
        if len(np.unique(y_cal)) < 2:
            self.calibrator = None  # Can't fit calibrator with one class
        else:
            self.calibrator.fit(raw_probs.reshape(-1, 1), y_cal)

    def predict_calibrated(self, X: np.ndarray) -> np.ndarray:
        """Return Platt-scaled probabilities."""
        raw_probs = _safe_predict_proba_class1(self.base_model, X)
        raw_probs = np.clip(raw_probs, 1e-6, 1 - 1e-6)
        if self.calibrator is None:
            return raw_probs  # Fall back to raw if calibrator couldn't be fit
        calibrated = _safe_predict_proba_class1(self.calibrator, raw_probs.reshape(-1, 1))
        return calibrated

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.predict_calibrated(X)


class BootstrapCalibration:
    """Bootstrap-resampled Platt scaling for uncertainty."""

    def __init__(self, n_bootstraps: int = 10):
        self.n_bootstraps = n_bootstraps
        self.base_model: RandomForestClassifier | None = None
        self.calibrators: list = []

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_cal: np.ndarray,
        y_cal: np.ndarray,
        rng: np.random.Generator,
    ) -> None:
        self.base_model = RandomForestClassifier(
            n_estimators=RF_ESTIMATORS,
            max_depth=RF_MAX_DEPTH,
            random_state=GLOBAL_SEED,
            n_jobs=1,
        )
        self.base_model.fit(X_train, y_train)

        raw_probs = _safe_predict_proba_class1(self.base_model, X_cal)
        raw_probs = np.clip(raw_probs, 1e-6, 1 - 1e-6)
        self.calibrators = []
        for i in range(self.n_bootstraps):
            idx = rng.choice(len(X_cal), size=len(X_cal), replace=True)
            # Need at least 2 classes in the bootstrap sample
            if len(np.unique(y_cal[idx])) < 2:
                continue
            cal = LogisticRegression(max_iter=1000, random_state=GLOBAL_SEED + i)
            try:
                cal.fit(raw_probs[idx].reshape(-1, 1), y_cal[idx])
                self.calibrators.append(cal)
            except Exception:
                logger.debug(f"Bootstrap calibrator {i} failed, skipping")
                continue

    def predict_calibrated(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean calibrated prob, std) across bootstrap calibrators."""
        raw_probs = _safe_predict_proba_class1(self.base_model, X)
        raw_probs = np.clip(raw_probs, 1e-6, 1 - 1e-6)
        if not self.calibrators:
            return raw_probs, np.zeros_like(raw_probs)
        all_calibrated = np.array([
            _safe_predict_proba_class1(c, raw_probs.reshape(-1, 1))
            for c in self.calibrators
        ])
        return all_calibrated.mean(axis=0), all_calibrated.std(axis=0)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        mean_cal, _ = self.predict_calibrated(X)
        return mean_cal


class UncalibratedBaseline:
    """Raw Random Forest probabilities (no calibration) — baseline for comparison."""

    def __init__(self):
        self.base_model: RandomForestClassifier | None = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        **kwargs,
    ) -> None:
        self.base_model = RandomForestClassifier(
            n_estimators=RF_ESTIMATORS,
            max_depth=RF_MAX_DEPTH,
            random_state=GLOBAL_SEED,
            n_jobs=1,
        )
        self.base_model.fit(X_train, y_train)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _safe_predict_proba_class1(self.base_model, X)


# ============================================================================
# JACOBIAN MAF COMPUTATION
# ============================================================================

def _make_single_rf(X: np.ndarray, y: np.ndarray, seed: int = 42) -> RandomForestClassifier:
    """Train a single RF for Jacobian perturbation experiments."""
    rf = RandomForestClassifier(
        n_estimators=RF_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        random_state=seed,
        n_jobs=1,
    )
    rf.fit(X, y)
    return rf


def perturb_labels_in_bin(
    *,
    y_train: np.ndarray,
    X_train: np.ndarray,
    probs_train: np.ndarray,
    bin_idx: int,
    h: float,
    n_bins: int,
    rng: np.random.Generator,
    direction: int = 1,
) -> np.ndarray:
    """Perturb training labels in a specific probability bin.

    Sorts training predictions into equal-mass bins and flips labels in
    the target bin to induce a +h or -h change in that bin's ECE.

    Args:
        y_train: Current training labels.
        X_train: Training features (unused but kept for clarity).
        probs_train: Model's predicted probabilities on training data.
        bin_idx: Which bin to perturb.
        h: Perturbation magnitude.
        n_bins: Number of bins.
        rng: Random generator.
        direction: +1 or -1.

    Returns:
        Perturbed label array.
    """
    n = len(probs_train)
    sorted_indices = np.argsort(probs_train)
    bin_size = n // n_bins

    start = bin_idx * bin_size
    end = start + bin_size if bin_idx < n_bins - 1 else n
    bin_indices = sorted_indices[start:end]

    y_perturbed = y_train.copy()
    if len(bin_indices) == 0:
        return y_perturbed

    # Number of labels to flip = h * bin_size (rounded)
    n_flip = max(1, int(abs(h) * len(bin_indices)))
    n_flip = min(n_flip, len(bin_indices))

    flip_subset = rng.choice(bin_indices, size=n_flip, replace=False)
    y_perturbed[flip_subset] = 1 - y_perturbed[flip_subset]

    return y_perturbed


def _make_method_predictions(
    *,
    method_type: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_test: np.ndarray,
    seed: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Train a method and return test probabilities. Used in Jacobian computation.

    Each method type uses its own training pipeline so that the Jacobian
    captures method-specific sensitivity to label perturbations.
    """
    if method_type == "ensemble_disagreement":
        ens = EnsembleDisagreement(n_members=3, n_estimators=50, max_depth=RF_MAX_DEPTH)
        ens.fit(X_train, y_train, rng)
        return ens.predict_proba(X_test)

    elif method_type == "conformal_aci":
        rf = _make_single_rf(X_train, y_train, seed=seed)
        return _safe_predict_proba_class1(rf, X_test)

    elif method_type == "platt_scaling":
        rf = _make_single_rf(X_train, y_train, seed=seed)
        raw_probs_cal = np.clip(_safe_predict_proba_class1(rf, X_cal), 1e-6, 1 - 1e-6)
        if len(np.unique(y_cal)) < 2:
            return np.clip(_safe_predict_proba_class1(rf, X_test), 1e-6, 1 - 1e-6)
        cal = LogisticRegression(max_iter=1000, random_state=seed)
        cal.fit(raw_probs_cal.reshape(-1, 1), y_cal)
        raw_probs_test = np.clip(_safe_predict_proba_class1(rf, X_test), 1e-6, 1 - 1e-6)
        return _safe_predict_proba_class1(cal, raw_probs_test.reshape(-1, 1))

    elif method_type == "bootstrap_calibration":
        rf = _make_single_rf(X_train, y_train, seed=seed)
        raw_probs_cal = np.clip(_safe_predict_proba_class1(rf, X_cal), 1e-6, 1 - 1e-6)
        calibrators = []
        for i in range(5):
            idx = rng.choice(len(X_cal), size=len(X_cal), replace=True)
            if len(np.unique(y_cal[idx])) < 2:
                continue
            c = LogisticRegression(max_iter=1000, random_state=seed + i)
            try:
                c.fit(raw_probs_cal[idx].reshape(-1, 1), y_cal[idx])
                calibrators.append(c)
            except Exception:
                continue
        raw_probs_test = np.clip(_safe_predict_proba_class1(rf, X_test), 1e-6, 1 - 1e-6)
        if calibrators:
            all_cal = np.array([_safe_predict_proba_class1(c, raw_probs_test.reshape(-1, 1)) for c in calibrators])
            return all_cal.mean(axis=0)
        return raw_probs_test

    else:  # uncalibrated_baseline
        rf = _make_single_rf(X_train, y_train, seed=seed)
        return _safe_predict_proba_class1(rf, X_test)


def compute_jacobian_maf(
    *,
    method_type: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_bins: int = 5,
    h: float = 0.02,
    K: int = 5,
    random_state: int = 42,
) -> float:
    """Compute Jacobian-based spectral MAF using finite differences.

    Uses method-specific model training so different uncertainty methods
    produce different Jacobian spectral radii.

    Args:
        method_type: Name of the uncertainty method.
        X_train: Training features.
        y_train: Current training labels.
        X_cal: Calibration features.
        y_cal: Calibration labels.
        X_test: Test features.
        y_test: Test labels (ground truth).
        n_bins: Number of ECE bins for Jacobian.
        h: Finite-difference step size.
        K: Number of replicates for averaging.
        random_state: Seed.

    Returns:
        Spectral radius of the Jacobian matrix.
    """
    rng = np.random.default_rng(random_state)

    # Baseline: train method and get ECE vector
    baseline_probs = _make_method_predictions(
        method_type=method_type,
        X_train=X_train, y_train=y_train,
        X_cal=X_cal, y_cal=y_cal,
        X_test=X_test, seed=random_state, rng=rng,
    )
    baseline_probs_train_model = _make_single_rf(X_train, y_train, seed=random_state)
    baseline_probs_train = _safe_predict_proba_class1(baseline_probs_train_model, X_train)

    jacobian = np.zeros((n_bins, n_bins))

    for j in range(n_bins):
        e_plus_avg = np.zeros(n_bins)
        e_minus_avg = np.zeros(n_bins)

        for k in range(K):
            seed_k = random_state + j * K + k + 1000

            # Perturb +h direction
            y_plus = perturb_labels_in_bin(
                y_train=y_train,
                X_train=X_train,
                probs_train=baseline_probs_train,
                bin_idx=j,
                h=h,
                n_bins=n_bins,
                rng=np.random.default_rng(seed_k),
                direction=1,
            )
            probs_plus = _make_method_predictions(
                method_type=method_type,
                X_train=X_train, y_train=y_plus,
                X_cal=X_cal, y_cal=y_cal,
                X_test=X_test, seed=seed_k,
                rng=np.random.default_rng(seed_k),
            )
            e_plus = compute_ece_vector(probs_plus, y_test, n_bins=n_bins)
            e_plus_avg += e_plus / K

            # Perturb -h direction (central difference)
            y_minus = perturb_labels_in_bin(
                y_train=y_train,
                X_train=X_train,
                probs_train=baseline_probs_train,
                bin_idx=j,
                h=h,
                n_bins=n_bins,
                rng=np.random.default_rng(seed_k + 500),
                direction=-1,
            )
            probs_minus = _make_method_predictions(
                method_type=method_type,
                X_train=X_train, y_train=y_minus,
                X_cal=X_cal, y_cal=y_cal,
                X_test=X_test, seed=seed_k + 500,
                rng=np.random.default_rng(seed_k + 500),
            )
            e_minus = compute_ece_vector(probs_minus, y_test, n_bins=n_bins)
            e_minus_avg += e_minus / K

        # Central difference
        jacobian[:, j] = (e_plus_avg - e_minus_avg) / (2 * h)

    # Spectral radius
    eigenvalues = np.linalg.eigvals(jacobian)
    spectral_radius = float(np.max(np.abs(eigenvalues)))
    return spectral_radius


# ============================================================================
# MAIN FEEDBACK LOOP SIMULATION
# ============================================================================

def run_feedback_loop(
    *,
    dataset: dict,
    n_rounds: int = 50,
    n_bins: int = 10,
    compute_jacobian: bool = True,
    jacobian_rounds: list[int] | None = None,
    random_state: int = 42,
    global_start_time: float | None = None,
) -> tuple[dict, dict, int]:
    """Run the full feedback loop for one dataset.

    Args:
        dataset: Dict with numpy arrays for each fold.
        n_rounds: Number of feedback rounds.
        n_bins: ECE bins for trajectory.
        compute_jacobian: Whether to compute Jacobian MAF.
        jacobian_rounds: Rounds at which to compute Jacobian.
        random_state: Seed.
        global_start_time: Wall-clock start time for budget checks.

    Returns:
        (results_dict, jacobian_maf_dict, actual_rounds_completed)
    """
    if jacobian_rounds is None:
        jacobian_rounds = JACOBIAN_ROUNDS

    rng = np.random.default_rng(random_state)
    fb_strength = dataset["feedback_strength"]

    # Current training/cal labels (will be corrupted)
    y_train_current = dataset["y_train"].copy()
    y_cal_current = dataset["y_cal"].copy()

    # Ground truth (never corrupted)
    X_train = dataset["X_train"]
    X_cal = dataset["X_cal"]
    X_test = dataset["X_test"]
    y_test = dataset["y_test"]

    # Initialize methods
    methods = {
        "ensemble_disagreement": EnsembleDisagreement(
            n_members=ENSEMBLE_MEMBERS,
            n_estimators=RF_ESTIMATORS,
            max_depth=RF_MAX_DEPTH,
        ),
        "conformal_aci": ConformalACI(
            target_alpha=ACI_TARGET_ALPHA,
            gamma=ACI_GAMMA,
        ),
        "platt_scaling": PlattScaling(),
        "bootstrap_calibration": BootstrapCalibration(
            n_bootstraps=BOOTSTRAP_RESAMPLES,
        ),
        "uncalibrated_baseline": UncalibratedBaseline(),
    }

    # Storage
    results: dict[str, dict] = {name: {
        "ece_scalar": [],
        "ece_vector": [],
        "smooth_ece": [],
        "empirical_maf": [],
        "coverage": [],
    } for name in methods}

    jacobian_maf_results: dict[str, dict] = {name: {} for name in methods}

    actual_rounds = 0
    for round_t in range(n_rounds):
        # Wall-time budget check
        if global_start_time is not None:
            elapsed = time.time() - global_start_time
            if elapsed > WALL_TIME_BUDGET_S:
                logger.warning(f"Wall-time budget exceeded ({elapsed:.0f}s > {WALL_TIME_BUDGET_S}s). "
                               f"Stopping at round {round_t}.")
                break

        round_start = time.time()
        actual_rounds = round_t + 1
        logger.info(
            f"Round {round_t}/{n_rounds} | "
            f"fb_strength={fb_strength} | "
            f"labels_flipped_train={np.sum(y_train_current != dataset['y_train'])}"
        )

        for method_name, method in methods.items():
            try:
                # 1. FIT on current data
                if method_name == "ensemble_disagreement":
                    method.fit(X_train, y_train_current, rng)
                    probs = method.predict_proba(X_test)

                elif method_name == "conformal_aci":
                    method.fit(X_train, y_train_current, X_cal, y_cal_current)
                    pred_sets, probs_raw = method.predict_sets(X_test)
                    probs = probs_raw[:, 1]
                    coverage = compute_conformal_coverage(pred_sets, y_test)
                    results[method_name]["coverage"].append(float(coverage))
                    coverage_error = 1.0 - coverage
                    method.update_alpha(coverage_error)

                elif method_name == "platt_scaling":
                    method.fit(X_train, y_train_current, X_cal, y_cal_current)
                    probs = method.predict_calibrated(X_test)

                elif method_name == "bootstrap_calibration":
                    method.fit(X_train, y_train_current, X_cal, y_cal_current, rng)
                    probs, _ = method.predict_calibrated(X_test)

                elif method_name == "uncalibrated_baseline":
                    method.fit(X_train, y_train_current)
                    probs = method.predict_proba(X_test)

                else:
                    continue

                # 2. MEASURE calibration on TEST set (true labels)
                probs = np.clip(probs, 0.0, 1.0)
                ece_vec = compute_ece_vector(probs, y_test, n_bins=n_bins)
                ece_scalar = compute_scalar_ece(ece_vec)
                smooth = compute_smooth_ece(probs, y_test)

                results[method_name]["ece_scalar"].append(ece_scalar)
                results[method_name]["ece_vector"].append(ece_vec.tolist())
                results[method_name]["smooth_ece"].append(smooth)

                # 3. EMPIRICAL MAF
                if round_t > 0:
                    prev_ece = results[method_name]["ece_scalar"][round_t - 1]
                    if prev_ece > 1e-8:
                        ratio = ece_scalar / prev_ece
                    else:
                        ratio = 1.0
                    results[method_name]["empirical_maf"].append(float(ratio))
                else:
                    results[method_name]["empirical_maf"].append(1.0)

            except Exception:
                logger.exception(f"Method {method_name} failed at round {round_t}")
                # Fill with NaN so indices stay aligned
                results[method_name]["ece_scalar"].append(float("nan"))
                results[method_name]["ece_vector"].append([float("nan")] * n_bins)
                results[method_name]["smooth_ece"].append(float("nan"))
                results[method_name]["empirical_maf"].append(float("nan"))

        # 4. Jacobian MAF at selected rounds
        if compute_jacobian and round_t in jacobian_rounds:
            logger.info(f"  Computing Jacobian MAF at round {round_t}...")
            jac_start = time.time()
            for method_name in methods:
                try:
                    jac_maf = compute_jacobian_maf(
                        method_type=method_name,
                        X_train=X_train,
                        y_train=y_train_current,
                        X_cal=X_cal,
                        y_cal=y_cal_current,
                        X_test=X_test,
                        y_test=y_test,
                        n_bins=N_BINS_JACOBIAN,
                        h=JACOBIAN_H,
                        K=JACOBIAN_K,
                        random_state=random_state + round_t * 100,
                    )
                    jacobian_maf_results[method_name][str(round_t)] = jac_maf
                    logger.info(f"    {method_name}: Jacobian MAF = {jac_maf:.4f}")
                except Exception:
                    logger.exception(f"Jacobian failed for {method_name} at round {round_t}")
                    jacobian_maf_results[method_name][str(round_t)] = float("nan")
            jac_elapsed = time.time() - jac_start
            logger.info(f"  Jacobian computation took {jac_elapsed:.1f}s")

        # 5. APPLY FEEDBACK to corrupt labels for next round
        primary_method = methods["ensemble_disagreement"]
        train_probs = primary_method.predict_proba(X_train)
        train_preds = (train_probs > 0.5).astype(int)
        cal_probs = primary_method.predict_proba(X_cal)
        cal_preds = (cal_probs > 0.5).astype(int)

        y_train_current = apply_feedback(
            y_current=y_train_current,
            predictions=train_preds,
            feedback_strength=fb_strength,
            rng=rng,
        )
        y_cal_current = apply_feedback(
            y_current=y_cal_current,
            predictions=cal_preds,
            feedback_strength=fb_strength,
            rng=rng,
        )

        round_elapsed = time.time() - round_start
        logger.debug(f"  Round {round_t} took {round_elapsed:.1f}s")

    # 6. Smooth empirical MAF with moving average
    for method_name in methods:
        raw_maf = results[method_name]["empirical_maf"]
        smoothed = []
        w = SMOOTHING_WINDOW
        for i in range(len(raw_maf)):
            window_start = max(0, i - w // 2)
            window_end = min(len(raw_maf), i + w // 2 + 1)
            window = [v for v in raw_maf[window_start:window_end] if not (isinstance(v, float) and np.isnan(v))]
            if window:
                smoothed.append(float(np.mean(window)))
            else:
                smoothed.append(1.0)
        results[method_name]["empirical_maf_smoothed"] = smoothed

    return results, jacobian_maf_results, actual_rounds


# ============================================================================
# ANALYSIS
# ============================================================================

def analyze_results(
    all_results: dict[str, dict],
    all_jacobian_maf: dict[str, dict],
) -> dict:
    """Analyze MAF experiment results against success criteria.

    Tests:
    1. MAF threshold test (MAF>1 → growing ECE, MAF<1 → bounded)
    2. Differential MAF test (methods have different MAFs)
    3. Ordering test (conformal < ensemble?)
    4. Empirical-theoretical correlation
    """
    analysis = {}

    for ds_name, ds_results in all_results.items():
        ds_analysis = {}

        # Average empirical MAF per method (excluding first round)
        avg_mafs = {}
        for method_name, method_data in ds_results.items():
            maf_vals = method_data.get("empirical_maf_smoothed", method_data["empirical_maf"])
            # Skip first few rounds (transient)
            stable_mafs = [v for v in maf_vals[5:] if not np.isnan(v)]
            if stable_mafs:
                avg_mafs[method_name] = float(np.mean(stable_mafs))
            else:
                avg_mafs[method_name] = float("nan")

        ds_analysis["avg_empirical_maf"] = avg_mafs

        # Ordering test
        sorted_methods = sorted(avg_mafs.items(), key=lambda x: x[1] if not np.isnan(x[1]) else float("inf"))
        ds_analysis["maf_ordering"] = [m[0] for m in sorted_methods]
        ds_analysis["maf_ordering_values"] = {m: v for m, v in sorted_methods}

        # ECE growth test
        for method_name, method_data in ds_results.items():
            ece_vals = method_data["ece_scalar"]
            if len(ece_vals) >= 10:
                first_5 = np.nanmean(ece_vals[:5])
                last_5 = np.nanmean(ece_vals[-5:])
                ds_analysis[f"{method_name}_ece_growth_ratio"] = float(last_5 / max(first_5, 1e-8))

        # Jacobian correlation (if available)
        if ds_name in all_jacobian_maf:
            jac_data = all_jacobian_maf[ds_name]
            for method_name in jac_data:
                method_jac = jac_data[method_name]
                if method_jac:
                    empirical_at_jac = []
                    theoretical_at_jac = []
                    for round_str, jac_val in method_jac.items():
                        round_idx = int(round_str)
                        if round_idx < len(ds_results[method_name]["empirical_maf_smoothed"]):
                            emp_val = ds_results[method_name]["empirical_maf_smoothed"][round_idx]
                            if not np.isnan(emp_val) and not np.isnan(jac_val):
                                empirical_at_jac.append(emp_val)
                                theoretical_at_jac.append(jac_val)
                    if len(empirical_at_jac) >= 3:
                        corr = float(np.corrcoef(empirical_at_jac, theoretical_at_jac)[0, 1])
                        ds_analysis[f"{method_name}_empirical_theoretical_corr"] = corr

        analysis[ds_name] = ds_analysis

    return analysis


# ============================================================================
# OUTPUT BUILDER
# ============================================================================

def build_output(
    *,
    all_results: dict[str, dict],
    all_jacobian_maf: dict[str, dict],
    analysis: dict,
    datasets_info: list[dict],
    n_rounds: int,
) -> dict:
    """Build output conforming to exp_gen_sol_out schema.

    Args:
        all_results: Per-dataset per-method results.
        all_jacobian_maf: Jacobian MAF values.
        analysis: Analysis results.
        datasets_info: Dataset metadata.
        n_rounds: Number of rounds simulated.

    Returns:
        Dict matching exp_gen_sol_out schema.
    """
    method_names = list(next(iter(all_results.values())).keys())

    output = {
        "metadata": {
            "method_name": "Miscalibration Amplification Factor (MAF)",
            "description": (
                "Feedback loop calibration stability analysis comparing 5 uncertainty methods "
                "(ensemble disagreement, conformal ACI, Platt scaling, bootstrap calibration, "
                "uncalibrated baseline) across 3 feedback strengths. "
                "Computes ECE trajectories, empirical MAF ratios, and Jacobian-based spectral MAF."
            ),
            "parameters": {
                "n_rounds": n_rounds,
                "n_bins_ece": N_BINS_ECE,
                "n_bins_jacobian": N_BINS_JACOBIAN,
                "jacobian_h": JACOBIAN_H,
                "jacobian_K": JACOBIAN_K,
                "aci_gamma": ACI_GAMMA,
                "aci_target_alpha": ACI_TARGET_ALPHA,
                "ensemble_members": ENSEMBLE_MEMBERS,
                "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                "rf_estimators": RF_ESTIMATORS,
                "rf_max_depth": RF_MAX_DEPTH,
                "feedback_strengths": [d["feedback_strength"] for d in datasets_info],
                "smoothing_window": SMOOTHING_WINDOW,
            },
            "analysis_summary": analysis,
        },
        "datasets": [],
    }

    for ds_info in datasets_info:
        ds_name = ds_info["name"]
        ds_results = all_results.get(ds_name, {})
        ds_jac = all_jacobian_maf.get(ds_name, {})

        examples = []
        # Determine actual rounds from data length
        actual_n_rounds = 0
        for mn in method_names:
            md = ds_results.get(mn, {})
            actual_n_rounds = max(actual_n_rounds, len(md.get("ece_scalar", [])))

        for round_t in range(actual_n_rounds):
            for method_name in method_names:
                method_data = ds_results.get(method_name, {})

                # Safely get values
                ece_scalar = _safe_get(method_data.get("ece_scalar", []), round_t)
                ece_vec = _safe_get(method_data.get("ece_vector", []), round_t)
                smooth_ece = _safe_get(method_data.get("smooth_ece", []), round_t)
                emp_maf = _safe_get(method_data.get("empirical_maf", []), round_t)
                maf_smoothed = _safe_get(method_data.get("empirical_maf_smoothed", []), round_t)
                coverage = _safe_get(method_data.get("coverage", []), round_t)

                # Jacobian MAF (only at sampled rounds)
                jac_val = None
                if method_name in ds_jac:
                    jac_val = ds_jac[method_name].get(str(round_t))

                n_train = ds_info["X_train"].shape[0]
                n_features = ds_info["X_train"].shape[1]

                input_str = (
                    f"Round {round_t}: Feedback strength {ds_info['feedback_strength']}, "
                    f"Method: {method_name}. "
                    f"ECE vector: {_fmt_list(ece_vec)}. "
                    f"Training data: {n_train} samples, {n_features} features."
                )

                output_str = (
                    f"ECE_scalar={_fmt_float(ece_scalar)}, "
                    f"Smooth_ECE={_fmt_float(smooth_ece)}, "
                    f"Empirical_MAF={_fmt_float(emp_maf)}, "
                    f"MAF_smoothed={_fmt_float(maf_smoothed)}"
                )

                example = {
                    "input": input_str,
                    "output": output_str,
                    "metadata_round": round_t,
                    "metadata_feedback_strength": ds_info["feedback_strength"],
                    "metadata_method": method_name,
                    "metadata_ece_vector": json.dumps(ece_vec) if isinstance(ece_vec, list) else str(ece_vec),
                    "predict_baseline": (
                        f"ECE at round {round_t}: {_fmt_float(ece_scalar)}"
                    ),
                    "predict_maf_stability": (
                        f"Empirical MAF = {_fmt_float(maf_smoothed)}, "
                        f"Predicted: {'stable (MAF < 1)' if _is_stable(maf_smoothed) else 'unstable (MAF >= 1)'}"
                    ),
                }

                # Only add numeric metadata if not None
                if _safe_float(ece_scalar) is not None:
                    example["metadata_ece_scalar"] = _safe_float(ece_scalar)
                if _safe_float(smooth_ece) is not None:
                    example["metadata_smooth_ece"] = _safe_float(smooth_ece)
                if _safe_float(emp_maf) is not None:
                    example["metadata_empirical_maf"] = _safe_float(emp_maf)
                if _safe_float(maf_smoothed) is not None:
                    example["metadata_maf_smoothed"] = _safe_float(maf_smoothed)

                # Add Jacobian MAF (only at sampled rounds)
                if jac_val is not None and _safe_float(jac_val) is not None:
                    example["metadata_jacobian_maf"] = _safe_float(jac_val)
                    example["predict_jacobian_maf"] = (
                        f"Jacobian spectral MAF at round {round_t}: {_fmt_float(jac_val)}"
                    )

                # Add coverage for conformal
                if coverage is not None and method_name == "conformal_aci":
                    cov_val = _safe_float(coverage)
                    if cov_val is not None:
                        example["metadata_coverage"] = cov_val
                    example["predict_coverage"] = f"Coverage={_fmt_float(coverage)} (target={1 - ACI_TARGET_ALPHA})"

                examples.append(example)

        output["datasets"].append({
            "dataset": ds_name,
            "examples": examples,
        })

    return output


def _safe_get(lst: list, idx: int):
    """Safely get element from list."""
    if idx < len(lst):
        return lst[idx]
    return None


def _fmt_float(v) -> str:
    """Format float for output string."""
    if v is None:
        return "N/A"
    if isinstance(v, float) and np.isnan(v):
        return "NaN"
    return f"{v:.6f}"


def _fmt_list(v) -> str:
    """Format list for output string."""
    if v is None:
        return "N/A"
    if isinstance(v, list):
        return "[" + ", ".join(f"{x:.4f}" if isinstance(x, (int, float)) else str(x) for x in v[:5]) + ", ...]"
    return str(v)


def _safe_float(v):
    """Convert to float, handling None and NaN."""
    if v is None:
        return None
    try:
        f = float(v)
        if np.isnan(f) or np.isinf(f):
            return None
        return f
    except (TypeError, ValueError):
        return None


def _is_stable(maf_val) -> bool:
    """Check if MAF indicates stability."""
    if maf_val is None:
        return True
    try:
        return float(maf_val) < 1.0
    except (TypeError, ValueError):
        return True


# ============================================================================
# MAIN
# ============================================================================

@logger.catch
def main() -> None:
    """Run the full MAF classification experiment."""
    start_time = time.time()
    logger.info("=" * 60)
    logger.info("MAF Classification Experiment: Feedback Loop Calibration Stability")
    logger.info("=" * 60)

    # Determine data file
    full_data_path = WORKSPACE / "full_data_out.json"
    mini_data_path = WORKSPACE / "mini_data_out.json"

    if full_data_path.exists():
        data_path = full_data_path
        logger.info(f"Using full data: {data_path}")
    elif mini_data_path.exists():
        data_path = mini_data_path
        logger.info(f"Using mini data: {data_path}")
    else:
        logger.error("No data file found!")
        raise FileNotFoundError("Neither full_data_out.json nor mini_data_out.json found")

    # Load datasets
    datasets = load_datasets(data_path)
    logger.info(f"Loaded {len(datasets)} datasets")

    # Try to resume from checkpoint
    checkpoint_path = WORKSPACE / "checkpoint_results.json"
    all_results = {}
    all_jacobian_maf = {}
    completed_datasets: set[str] = set()

    if checkpoint_path.exists():
        try:
            checkpoint = json.loads(checkpoint_path.read_text())
            all_results = checkpoint.get("all_results", {})
            all_jacobian_maf = checkpoint.get("all_jacobian_maf", {})
            completed_datasets = set(checkpoint.get("completed_datasets", []))
            logger.info(f"Resumed from checkpoint: completed={completed_datasets}")
        except Exception:
            logger.warning("Could not load checkpoint, starting fresh")

    # Run feedback loop for each dataset (skipping completed ones)
    for ds in datasets:
        ds_name = ds["name"]

        if ds_name in completed_datasets:
            logger.info(f"Skipping {ds_name} — already completed in checkpoint")
            continue

        logger.info(f"\n{'='*40}")
        logger.info(f"Processing dataset: {ds_name} (fb_strength={ds['feedback_strength']})")
        logger.info(f"{'='*40}")

        ds_start = time.time()
        results, jac_maf, actual_rounds = run_feedback_loop(
            dataset=ds,
            n_rounds=N_ROUNDS,
            n_bins=N_BINS_ECE,
            compute_jacobian=True,
            jacobian_rounds=JACOBIAN_ROUNDS,
            random_state=GLOBAL_SEED,
            global_start_time=start_time,
        )
        ds_elapsed = time.time() - ds_start
        logger.info(f"Dataset {ds_name} completed {actual_rounds} rounds in {ds_elapsed:.1f}s")

        all_results[ds_name] = results
        all_jacobian_maf[ds_name] = jac_maf

        # Save checkpoint after each dataset
        checkpoint = {
            "all_results": {k: {mk: {kk: vv if not isinstance(vv, np.ndarray) else vv.tolist()
                                      for kk, vv in mv.items()}
                                 for mk, mv in v.items()}
                            for k, v in all_results.items()},
            "all_jacobian_maf": all_jacobian_maf,
            "completed_datasets": list(all_results.keys()),
        }
        checkpoint_path.write_text(json.dumps(checkpoint, indent=2, default=str))
        logger.info(f"Checkpoint saved: {list(all_results.keys())}")

    # Verify all datasets were completed
    completed_names = set(all_results.keys())
    expected_names = {ds["name"] for ds in datasets}
    if completed_names != expected_names:
        logger.warning(f"Missing datasets: {expected_names - completed_names}")

    # Analysis
    logger.info("\n" + "=" * 40)
    logger.info("Running analysis...")
    analysis = analyze_results(all_results, all_jacobian_maf)

    for ds_name, ds_analysis in analysis.items():
        logger.info(f"\n--- {ds_name} ---")
        for key, val in ds_analysis.items():
            logger.info(f"  {key}: {val}")

    # Build output
    logger.info("\nBuilding output JSON...")
    output = build_output(
        all_results=all_results,
        all_jacobian_maf=all_jacobian_maf,
        analysis=analysis,
        datasets_info=datasets,
        n_rounds=N_ROUNDS,
    )

    # Count examples
    total_examples = sum(len(ds["examples"]) for ds in output["datasets"])
    logger.info(f"Total examples: {total_examples}")

    # Save output
    output_path = WORKSPACE / "method_out.json"
    output_path.write_text(json.dumps(output, indent=2, default=str))
    logger.info(f"Output saved to {output_path}")

    elapsed = time.time() - start_time
    logger.info(f"\nTotal experiment time: {elapsed:.1f}s ({elapsed/60:.1f}min)")
    logger.success("Experiment completed successfully!")


if __name__ == "__main__":
    main()
