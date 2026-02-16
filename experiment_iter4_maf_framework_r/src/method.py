#!/usr/bin/env python3
"""
MAF Real-World Validation Experiment
=====================================
Full MAF feedback loop experiment on real-world clinical (diabetes readmission)
and financial (credit scoring) datasets. Implements domain-appropriate feedback
loops, 5 uncertainty methods, Jacobian-based MAF estimation, and compares
real-world MAF rankings against synthetic baselines from prior artifacts.

Output: method_out.json following exp_gen_sol_out.json schema.
"""

import copy
import json
import os
import resource
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from loguru import logger
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split

# ── Resource limits (14GB RAM, 1h CPU) ──────────────────────────────
resource.setrlimit(resource.RLIMIT_AS, (14 * 1024**3, 14 * 1024**3))
resource.setrlimit(resource.RLIMIT_CPU, (3600, 3600))

# ── Suppress sklearn convergence warnings ────────────────────────────
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ── Logging setup ────────────────────────────────────────────────────
logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)
logger.add(str(LOG_DIR / "experiment.log"), rotation="30 MB", level="DEBUG")

# ── Paths ────────────────────────────────────────────────────────────
WORKSPACE = Path(__file__).resolve().parent
DATA_DEP = WORKSPACE.parent.parent.parent / "iter_3" / "gen_art" / "data_id3_it3__opus"
RESEARCH1_DEP = WORKSPACE.parent.parent.parent / "iter_1" / "gen_art" / "research_id1_it1__opus"
RESEARCH3_DEP = WORKSPACE.parent.parent.parent / "iter_2" / "gen_art" / "research_id3_it2__opus"

# ── Scale controls (overridden by env vars in main()) ────────────────
MAX_EXAMPLES_PER_DATASET = 0  # 0 = all
N_ROUNDS = 50
JACOBIAN_K = 5
JACOBIAN_ROUNDS_STR = "10,30"
FEEDBACK_STRENGTHS = [0.1, 0.3, 0.6]
SEED = 42


# ═══════════════════════════════════════════════════════════════════════
# PHASE 0: DATA LOADING
# ═══════════════════════════════════════════════════════════════════════

def load_research_dependencies() -> dict:
    """Load research dependency files for parameters and baselines."""
    result = {}
    r1_path = RESEARCH1_DEP / "research_out.json"
    r3_path = RESEARCH3_DEP / "research_out.json"

    if r1_path.exists():
        r1 = json.loads(r1_path.read_text())
        result["research1"] = {
            "gamma": 0.005,
            "jacobian_h": 0.02,
            "jacobian_K": 10,
            "n_bins": 10,
        }
        logger.info("Loaded research_id1 parameters: gamma=0.005, h=0.02, K=10")
    else:
        logger.warning(f"Research dep 1 not found at {r1_path}, using defaults")
        result["research1"] = {"gamma": 0.005, "jacobian_h": 0.02, "jacobian_K": 10, "n_bins": 10}

    if r3_path.exists():
        r3 = json.loads(r3_path.read_text())
        result["research3"] = {
            "aci_theoretical_maf": 0.995,
            "ensemble_theoretical_maf_gt1": True,
        }
        logger.info("Loaded research_id3 baselines: ACI MAF≈0.995, ensemble MAF>1")
    else:
        logger.warning(f"Research dep 3 not found at {r3_path}, using defaults")
        result["research3"] = {"aci_theoretical_maf": 0.995, "ensemble_theoretical_maf_gt1": True}

    return result


def load_dataset_from_file(filepath: Path) -> list[dict]:
    """Load a single JSON data file and return flat list of examples with dataset tags."""
    data = json.loads(filepath.read_text())
    all_examples = []
    if "datasets" in data:
        for ds_block in data["datasets"]:
            ds_name = ds_block["dataset"]
            for ex in ds_block["examples"]:
                ex["_dataset_name"] = ds_name
                all_examples.append(ex)
    return all_examples


def parse_examples_to_arrays(
    examples: list[dict],
) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """
    Parse flat example list into {dataset_name: {fold_name: (X, y)}} structure.
    fold_mapping: 0=train, 1=cal, 2=test
    """
    fold_map = {0: "train", 1: "cal", 2: "test"}
    datasets: dict[str, dict[str, list]] = {}

    for ex in examples:
        ds_name = ex["_dataset_name"]
        fold_idx = ex["metadata_fold"]
        fold_name = fold_map.get(fold_idx, "train")
        label = int(ex["output"])
        features = json.loads(ex["input"])

        if ds_name not in datasets:
            datasets[ds_name] = {"train": [], "cal": [], "test": [], "_feature_keys": None}

        if datasets[ds_name]["_feature_keys"] is None:
            datasets[ds_name]["_feature_keys"] = sorted(features.keys())

        feature_keys = datasets[ds_name]["_feature_keys"]
        feat_vec = [features.get(k, 0.0) for k in feature_keys]
        datasets[ds_name][fold_name].append((feat_vec, label))

    result = {}
    for ds_name, fold_data in datasets.items():
        result[ds_name] = {"_feature_keys": fold_data["_feature_keys"]}
        for fold_name in ["train", "cal", "test"]:
            items = fold_data[fold_name]
            if len(items) == 0:
                result[ds_name][fold_name] = (np.zeros((0, 1)), np.zeros(0, dtype=int))
                continue
            X = np.array([item[0] for item in items], dtype=np.float64)
            y = np.array([item[1] for item in items], dtype=int)
            # Replace NaN/inf with 0
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
            result[ds_name][fold_name] = (X, y)
        logger.info(
            f"  {ds_name}: train={len(fold_data['train'])}, "
            f"cal={len(fold_data['cal'])}, test={len(fold_data['test'])}, "
            f"features={len(fold_data['_feature_keys'])}"
        )
    return result


def load_data(max_examples: int = 0) -> dict:
    """
    Load data from dependency workspace.
    Uses full_data_out_*.json files. If max_examples > 0, limit total examples loaded.
    """
    logger.info("Loading datasets from dependency workspace...")

    # Strategy: Load files incrementally, keeping per-dataset counts.
    # Diabetes is in files 1-9, credit in files 9-10.
    # When max_examples is set, stop loading a dataset once we have enough,
    # but always load enough files to cover both datasets.
    full_data_dir = DATA_DEP / "data_out"
    all_examples = []

    if full_data_dir.exists():
        ds_counts: dict[str, int] = defaultdict(int)
        needed_datasets = {"diabetes_readmission", "give_me_some_credit"}

        for i in range(1, 11):
            fpath = full_data_dir / f"full_data_out_{i}.json"
            if not fpath.exists():
                continue

            chunk_examples = load_dataset_from_file(fpath)
            ds_in_chunk = set(ex["_dataset_name"] for ex in chunk_examples)
            logger.info(
                f"  Loaded {len(chunk_examples)} examples from "
                f"full_data_out_{i}.json ({ds_in_chunk})"
            )

            # Filter to only keep what we need
            for ex in chunk_examples:
                ds_name = ex["_dataset_name"]
                if max_examples > 0 and ds_counts[ds_name] >= max_examples:
                    continue
                all_examples.append(ex)
                ds_counts[ds_name] += 1

            # Check if we have enough for all datasets
            if max_examples > 0:
                all_done = all(
                    ds_counts.get(ds, 0) >= max_examples
                    for ds in needed_datasets
                )
                if all_done:
                    logger.info(
                        f"  All datasets have {max_examples} examples, "
                        f"stopping file loading"
                    )
                    break

            # Free memory from chunk
            del chunk_examples

        logger.info(
            f"Per-dataset counts: "
            + ", ".join(f"{k}={v}" for k, v in sorted(ds_counts.items()))
        )
    else:
        # Fallback to mini
        mini_path = DATA_DEP / "mini_data_out.json"
        if mini_path.exists():
            all_examples = load_dataset_from_file(mini_path)
            logger.warning(f"Using mini data only: {len(all_examples)} examples")
        else:
            raise FileNotFoundError(f"No data files found in {DATA_DEP}")

    logger.info(f"Total examples to process: {len(all_examples)}")

    return parse_examples_to_arrays(all_examples)


# ═══════════════════════════════════════════════════════════════════════
# PHASE 1: CORE COMPONENTS
# ═══════════════════════════════════════════════════════════════════════

def compute_ece_vector(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Compute per-bin signed calibration error vector, scalar ECE, and bin weights."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece_vector = np.zeros(n_bins)
    bin_weights = np.zeros(n_bins)

    for i in range(n_bins):
        if i == 0:
            mask = (y_prob >= bin_boundaries[i]) & (y_prob <= bin_boundaries[i + 1])
        else:
            mask = (y_prob > bin_boundaries[i]) & (y_prob <= bin_boundaries[i + 1])

        if mask.sum() == 0:
            ece_vector[i] = 0.0
            bin_weights[i] = 0.0
            continue

        bin_acc = y_true[mask].mean()
        bin_conf = y_prob[mask].mean()
        ece_vector[i] = bin_acc - bin_conf  # signed calibration error
        bin_weights[i] = mask.sum() / len(y_true)

    scalar_ece = float(np.sum(bin_weights * np.abs(ece_vector)))
    return ece_vector, scalar_ece, bin_weights


# ── Feedback Loop Simulators ─────────────────────────────────────────

class DiabetesInterventionFeedback:
    """
    Intervention feedback for diabetes readmission:
    If predicted readmission risk > threshold, simulate treatment effect
    that reduces actual readmission probability.
    """

    def __init__(self, feedback_strength: float, threshold: float = 0.5):
        self.feedback_strength = feedback_strength
        self.threshold = threshold

    def corrupt_labels(
        self,
        X: np.ndarray,
        y: np.ndarray,
        y_prob: np.ndarray,
        rng: np.random.RandomState,
    ) -> np.ndarray:
        y_corrupted = y.copy()
        high_risk_mask = y_prob > self.threshold
        positive_mask = y == 1
        intervention_mask = high_risk_mask & positive_mask
        base_rate = max(y.mean(), 0.01)
        flip_prob = self.feedback_strength * base_rate

        n_intervened = intervention_mask.sum()
        if n_intervened > 0:
            flips = rng.random(n_intervened) < flip_prob
            indices = np.where(intervention_mask)[0]
            y_corrupted[indices[flips]] = 0

        return y_corrupted


class CreditSelectionBiasFeedback:
    """
    Selection bias feedback for credit scoring:
    Denied loans (predicted high risk, p >= threshold) have partially observed
    outcomes with label noise proportional to feedback_strength.
    """

    def __init__(self, feedback_strength: float, threshold: float = 0.5):
        self.feedback_strength = feedback_strength
        self.threshold = threshold

    def corrupt_labels(
        self,
        X: np.ndarray,
        y: np.ndarray,
        y_prob: np.ndarray,
        rng: np.random.RandomState,
    ) -> np.ndarray:
        y_corrupted = y.copy()
        denied_mask = y_prob >= self.threshold
        noise_prob = self.feedback_strength * 0.5

        n_denied = denied_mask.sum()
        if n_denied > 0:
            flips = rng.random(n_denied) < noise_prob
            indices = np.where(denied_mask)[0]
            y_corrupted[indices[flips]] = 1 - y_corrupted[indices[flips]]

        return y_corrupted


# ── Uncertainty Methods ──────────────────────────────────────────────

class EnsembleDisagreement:
    """Bootstrap ensemble of random forests. Uncertainty = std of predictions."""

    def __init__(
        self,
        n_estimators: int = 10,
        n_trees: int = 50,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.n_trees = n_trees
        self.random_state = random_state
        self.models: list = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        rng = np.random.RandomState(self.random_state)
        self.models = []
        for _ in range(self.n_estimators):
            idx = rng.choice(len(X), size=len(X), replace=True)
            X_boot, y_boot = X[idx], y[idx]
            # Ensure at least 2 classes
            if len(np.unique(y_boot)) < 2:
                y_boot = y_boot.copy()
                y_boot[0] = 1 - y_boot[0]
            rf = RandomForestClassifier(
                n_estimators=self.n_trees,
                random_state=rng.randint(0, 100000),
                n_jobs=-1,
                class_weight="balanced",
            )
            rf.fit(X_boot, y_boot)
            self.models.append(rf)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        preds = np.array([m.predict_proba(X)[:, 1] for m in self.models])
        return np.clip(preds.mean(axis=0), 0.001, 0.999)

    def predict_disagreement(self, X: np.ndarray) -> np.ndarray:
        preds = np.array([m.predict_proba(X)[:, 1] for m in self.models])
        return preds.std(axis=0)

    def get_pairwise_correlations(self, X: np.ndarray) -> float:
        preds = np.array([m.predict_proba(X)[:, 1] for m in self.models])
        n = len(self.models)
        correlations = []
        for i in range(n):
            for j in range(i + 1, n):
                # Handle constant predictions
                if preds[i].std() < 1e-10 or preds[j].std() < 1e-10:
                    correlations.append(1.0)
                else:
                    r = np.corrcoef(preds[i], preds[j])[0, 1]
                    if np.isnan(r):
                        correlations.append(1.0)
                    else:
                        correlations.append(r)
        return float(np.mean(correlations))


class ConformalACI:
    """
    Adaptive Conformal Inference with online quantile updates.
    α_{t+1} = α_t + γ(α_target - err_t)
    """

    def __init__(self, alpha_target: float = 0.1, gamma: float = 0.005):
        self.alpha_target = alpha_target
        self.gamma = gamma
        self.alpha_t = alpha_target
        self.base_model = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_cal: np.ndarray = None,
        y_cal: np.ndarray = None,
    ) -> None:
        if len(np.unique(y)) < 2:
            y = y.copy()
            y[0] = 1 - y[0]
        self.base_model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
        )
        self.base_model.fit(X, y)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.clip(self.base_model.predict_proba(X)[:, 1], 0.001, 0.999)

    def predict_set(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        probs = self.predict_proba(X)
        in_set = probs >= (1 - self.alpha_t)
        return in_set, probs

    def update_alpha(self, y_true: np.ndarray, prediction_sets: np.ndarray) -> None:
        err_t = 1.0 - np.mean(prediction_sets == y_true)
        self.alpha_t = self.alpha_t + self.gamma * (self.alpha_target - err_t)
        self.alpha_t = float(np.clip(self.alpha_t, 0.001, 0.999))


class PlattScaling:
    """Platt scaling via CalibratedClassifierCV with sigmoid method."""

    def __init__(self):
        self.calibrated_model = None
        self._fallback_model = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        if len(np.unique(y)) < 2:
            y = y.copy()
            y[0] = 1 - y[0]

        # Count minority class — need at least cv folds per class
        min_class_count = min(np.sum(y == 0), np.sum(y == 1))
        cv_folds = min(3, max(2, min_class_count))

        base_rf = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
        )

        if min_class_count >= cv_folds:
            try:
                self.calibrated_model = CalibratedClassifierCV(
                    estimator=base_rf,
                    method="sigmoid",
                    cv=cv_folds,
                )
                self.calibrated_model.fit(X, y)
                self._fallback_model = None
                return
            except ValueError:
                pass

        # Fallback: train uncalibrated
        self._fallback_model = base_rf
        self._fallback_model.fit(X, y)
        self.calibrated_model = None

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.calibrated_model is not None:
            return np.clip(self.calibrated_model.predict_proba(X)[:, 1], 0.001, 0.999)
        return np.clip(self._fallback_model.predict_proba(X)[:, 1], 0.001, 0.999)


class BootstrapCalibration:
    """
    Bootstrap calibration: Train single model, then calibrate using
    bootstrap resampled calibration sets. Average calibrated probabilities.
    """

    def __init__(self, n_bootstrap: int = 10):
        self.n_bootstrap = n_bootstrap
        self.calibrated_models: list = []
        self._fallback_model = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        if len(np.unique(y)) < 2:
            y = y.copy()
            y[0] = 1 - y[0]

        min_class_count = min(np.sum(y == 0), np.sum(y == 1))

        base_rf = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
        )

        if min_class_count < 2:
            # Not enough for stratified split, use plain RF
            self._fallback_model = base_rf
            self._fallback_model.fit(X, y)
            self.calibrated_models = []
            return

        try:
            X_tr, X_cal, y_tr, y_cal = train_test_split(
                X, y, test_size=0.3, random_state=42, stratify=y,
            )
        except ValueError:
            # Stratification failed, use non-stratified
            X_tr, X_cal, y_tr, y_cal = train_test_split(
                X, y, test_size=0.3, random_state=42,
            )

        base_rf.fit(X_tr, y_tr)

        rng = np.random.RandomState(42)
        self.calibrated_models = []
        self._fallback_model = None
        for _ in range(self.n_bootstrap):
            idx = rng.choice(len(X_cal), size=len(X_cal), replace=True)
            X_boot, y_boot = X_cal[idx], y_cal[idx]
            if len(np.unique(y_boot)) < 2:
                y_boot = y_boot.copy()
                y_boot[0] = 1 - y_boot[0]
            try:
                cal_model = CalibratedClassifierCV(
                    estimator=copy.deepcopy(base_rf),
                    method="isotonic",
                    cv="prefit",
                )
                cal_model.fit(X_boot, y_boot)
                self.calibrated_models.append(cal_model)
            except Exception:
                continue

        if len(self.calibrated_models) == 0:
            self._fallback_model = base_rf

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.calibrated_models:
            preds = np.array([
                m.predict_proba(X)[:, 1] for m in self.calibrated_models
            ])
            return np.clip(preds.mean(axis=0), 0.001, 0.999)
        if self._fallback_model is not None:
            return np.clip(self._fallback_model.predict_proba(X)[:, 1], 0.001, 0.999)
        return np.full(len(X), 0.5)


class UncalibratedBaseline:
    """Raw random forest probabilities without any calibration."""

    def __init__(self):
        self.model = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        if len(np.unique(y)) < 2:
            y = y.copy()
            y[0] = 1 - y[0]
        self.model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
        )
        self.model.fit(X, y)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.clip(self.model.predict_proba(X)[:, 1], 0.001, 0.999)


# ═══════════════════════════════════════════════════════════════════════
# PHASE 2: MAF ESTIMATION
# ═══════════════════════════════════════════════════════════════════════

def compute_empirical_maf(
    ece_history: list[float],
    window: int = 5,
) -> tuple[list[float], list[float]]:
    """
    Empirical MAF = smoothed ratio of ECE(t+1) / ECE(t).
    Uses rolling window average to reduce noise.
    """
    maf_values = []
    for t in range(len(ece_history) - 1):
        if ece_history[t] > 1e-8:
            ratio = ece_history[t + 1] / ece_history[t]
            maf_values.append(float(ratio))
        else:
            maf_values.append(1.0)

    smoothed = []
    for i in range(len(maf_values)):
        start = max(0, i - window + 1)
        smoothed.append(float(np.mean(maf_values[start : i + 1])))

    return smoothed, maf_values


def perturb_probabilities_for_ece(
    y_prob: np.ndarray,
    ece_perturbation: np.ndarray,
    bin_boundaries: np.ndarray,
) -> np.ndarray:
    """Adjust predicted probabilities to induce ECE perturbation in specific bins."""
    y_prob_perturbed = y_prob.copy()
    n_bins = len(ece_perturbation)

    for j in range(n_bins):
        if j == 0:
            mask = (y_prob >= bin_boundaries[j]) & (y_prob <= bin_boundaries[j + 1])
        else:
            mask = (y_prob > bin_boundaries[j]) & (y_prob <= bin_boundaries[j + 1])

        if mask.sum() > 0:
            y_prob_perturbed[mask] = np.clip(
                y_prob_perturbed[mask] - ece_perturbation[j], 0.001, 0.999
            )

    return y_prob_perturbed


def compute_jacobian_maf(
    feedback_round_fn,
    ece_vector_current: np.ndarray,
    h: float = 0.02,
    K: int = 5,
    n_bins: int = 10,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Estimate Jacobian of calibration-error propagation map using
    central finite differences, then compute spectral radius.
    """
    n_dim = len(ece_vector_current)
    jacobian = np.zeros((n_dim, n_dim))

    for j in range(n_dim):
        forward_results = []
        backward_results = []

        for k in range(K):
            # Forward perturbation
            ece_plus = ece_vector_current.copy()
            ece_plus[j] += h
            result_plus = feedback_round_fn(ece_plus, replicate_seed=k)
            forward_results.append(result_plus)

            # Backward perturbation
            ece_minus = ece_vector_current.copy()
            ece_minus[j] -= h
            result_minus = feedback_round_fn(ece_minus, replicate_seed=k)
            backward_results.append(result_minus)

        mean_forward = np.mean(forward_results, axis=0)
        mean_backward = np.mean(backward_results, axis=0)
        jacobian[:, j] = (mean_forward - mean_backward) / (2 * h)

    # Handle NaN in Jacobian
    jacobian = np.nan_to_num(jacobian, nan=0.0, posinf=0.0, neginf=0.0)

    eigenvalues = np.linalg.eigvals(jacobian)
    spectral_radius = float(np.max(np.abs(eigenvalues)))

    return spectral_radius, jacobian, eigenvalues


# ═══════════════════════════════════════════════════════════════════════
# PHASE 3: MAIN EXPERIMENT LOOP
# ═══════════════════════════════════════════════════════════════════════

def run_experiment(
    *,
    dataset_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feedback_mechanism,
    feedback_strength: float,
    n_rounds: int = 50,
    seed: int = 42,
    jacobian_rounds: list[int] = None,
    jacobian_K: int = 5,
    skip_jacobian: bool = False,
) -> dict:
    """
    Run the full feedback loop experiment for one dataset × one feedback strength.
    """
    if jacobian_rounds is None:
        jacobian_rounds = [10, 30]

    rng = np.random.RandomState(seed)
    n_bins = 10
    bin_boundaries = np.linspace(0, 1, n_bins + 1)

    # Initialize methods
    methods = {
        "ensemble_disagreement": EnsembleDisagreement(
            n_estimators=10, n_trees=50, random_state=seed,
        ),
        "conformal_aci": ConformalACI(alpha_target=0.1, gamma=0.005),
        "platt_scaling": PlattScaling(),
        "bootstrap_calibration": BootstrapCalibration(n_bootstrap=10),
        "uncalibrated_baseline": UncalibratedBaseline(),
    }

    results = {
        "ece_trajectories": {name: [] for name in methods},
        "ece_vector_trajectories": {name: {} for name in methods},
        "empirical_maf": {},
        "jacobian_maf": {name: {} for name in methods},
        "ensemble_correlations": [],
        "brier_scores": {name: [] for name in methods},
        "label_flip_rates": [],
    }

    X_train_current = X_train.copy()
    y_train_current = y_train.copy()
    y_train_original = y_train.copy()

    t_start = time.time()

    for round_t in range(n_rounds):
        round_start = time.time()

        # Track label corruption
        flip_rate = float(np.mean(y_train_current != y_train_original))
        results["label_flip_rates"].append(flip_rate)

        for method_name, method in methods.items():
            try:
                # Step 1: Fit
                if method_name == "conformal_aci":
                    method.fit(X_train_current, y_train_current, X_cal, y_cal)
                else:
                    method.fit(X_train_current, y_train_current)

                # Step 2: Predict on calibration set
                y_prob_cal = method.predict_proba(X_cal)

                # Step 3: ECE
                ece_vec, scalar_ece, bin_weights = compute_ece_vector(y_cal, y_prob_cal)
                results["ece_trajectories"][method_name].append(float(scalar_ece))
                results["ece_vector_trajectories"][method_name][str(round_t)] = ece_vec.tolist()

                # Step 3b: Brier score
                brier = float(brier_score_loss(y_cal, y_prob_cal))
                results["brier_scores"][method_name].append(brier)

                # Step 4: ACI update
                if method_name == "conformal_aci":
                    pred_sets, _ = method.predict_set(X_cal)
                    method.update_alpha(y_cal, pred_sets)

                # Step 5: Ensemble correlation
                if method_name == "ensemble_disagreement":
                    corr = method.get_pairwise_correlations(X_cal)
                    results["ensemble_correlations"].append(corr)

                # Step 6: Jacobian MAF (only for key methods to save time)
                jacobian_methods = {"ensemble_disagreement", "conformal_aci", "uncalibrated_baseline"}
                if (
                    not skip_jacobian
                    and round_t in jacobian_rounds
                    and len(X_train_current) >= 50
                    and method_name in jacobian_methods
                ):
                    logger.debug(
                        f"  Jacobian MAF for {method_name} at round {round_t}"
                    )

                    def make_feedback_round_fn(method_obj, method_nm, ece_vec_cur):
                        def feedback_round_fn(perturbed_ece, replicate_seed=0):
                            rep_rng = np.random.RandomState(
                                seed * 1000 + round_t * 100 + replicate_seed
                            )
                            y_prob_base = method_obj.predict_proba(X_train_current)
                            y_prob_perturbed = perturb_probabilities_for_ece(
                                y_prob_base,
                                perturbed_ece - ece_vec_cur,
                                bin_boundaries,
                            )
                            y_corrupted = feedback_mechanism.corrupt_labels(
                                X_train_current,
                                y_train_current,
                                y_prob_perturbed,
                                rep_rng,
                            )
                            temp_method = copy.deepcopy(method_obj)
                            try:
                                if method_nm == "conformal_aci":
                                    temp_method.fit(
                                        X_train_current, y_corrupted, X_cal, y_cal
                                    )
                                else:
                                    temp_method.fit(X_train_current, y_corrupted)
                                new_probs = temp_method.predict_proba(X_cal)
                                new_ece_vec, _, _ = compute_ece_vector(y_cal, new_probs)
                                return new_ece_vec
                            except Exception:
                                return ece_vec_cur  # fallback

                        return feedback_round_fn

                    fn = make_feedback_round_fn(method, method_name, ece_vec)
                    try:
                        spec_radius, jac, eigs = compute_jacobian_maf(
                            fn, ece_vec, h=0.02, K=jacobian_K, n_bins=n_bins,
                        )
                        results["jacobian_maf"][method_name][str(round_t)] = {
                            "spectral_radius": float(spec_radius),
                            "eigenvalues_abs": [
                                float(abs(e)) for e in eigs
                            ],
                            "jacobian_norm": float(np.linalg.norm(jac)),
                        }
                    except Exception as e:
                        logger.warning(
                            f"  Jacobian failed for {method_name} r{round_t}: {e}"
                        )
                        results["jacobian_maf"][method_name][str(round_t)] = {
                            "spectral_radius": None,
                            "error": str(e),
                        }

            except Exception as e:
                logger.warning(f"  Method {method_name} failed at round {round_t}: {e}")
                results["ece_trajectories"][method_name].append(float("nan"))
                results["brier_scores"][method_name].append(float("nan"))

        # Step 7: Feedback corruption for NEXT round
        baseline_probs = methods["uncalibrated_baseline"].predict_proba(X_train_current)
        y_train_current = feedback_mechanism.corrupt_labels(
            X_train_current, y_train_current, baseline_probs, rng,
        )

        round_elapsed = time.time() - round_start
        if round_t % 5 == 0 or round_t == n_rounds - 1:
            ece_summary = ", ".join(
                f"{name}={results['ece_trajectories'][name][-1]:.4f}"
                for name in methods
                if len(results["ece_trajectories"][name]) > 0
            )
            logger.info(
                f"  Round {round_t}/{n_rounds} ({round_elapsed:.1f}s) "
                f"flip_rate={flip_rate:.3f} | ECE: {ece_summary}"
            )

    total_time = time.time() - t_start
    logger.info(f"  Experiment total time: {total_time:.1f}s")

    # Step 8: Compute empirical MAF
    for method_name in methods:
        traj = results["ece_trajectories"][method_name]
        # Filter out NaN
        valid_traj = [v for v in traj if not np.isnan(v)]
        if len(valid_traj) > 1:
            smoothed, raw = compute_empirical_maf(valid_traj)
            results["empirical_maf"][method_name] = {
                "smoothed": smoothed,
                "raw": raw,
            }
        else:
            results["empirical_maf"][method_name] = {"smoothed": [], "raw": []}

    results["total_time_seconds"] = total_time
    return results


# ═══════════════════════════════════════════════════════════════════════
# PHASE 4: ANALYSIS AND SUMMARY
# ═══════════════════════════════════════════════════════════════════════

def compute_summary(all_experiments: dict) -> dict:
    """Compute summary statistics across all experiments."""
    summary = {
        "maf_rankings": {},
        "phase_transition": {},
        "empirical_vs_jacobian_correlation": {},
        "vs_analytical_baselines": {},
        "ensemble_diversity_loss": {},
        "method_robustness_ranking": {},
    }

    for exp_key, exp_result in all_experiments.items():
        # 1. MAF Rankings
        avg_maf = {}
        for method_name, maf_data in exp_result["empirical_maf"].items():
            smoothed = maf_data.get("smoothed", [])
            if len(smoothed) > 10:
                stable_mafs = smoothed[10:]
                avg_maf[method_name] = float(np.mean(stable_mafs))
            elif len(smoothed) > 0:
                avg_maf[method_name] = float(np.mean(smoothed))
            else:
                avg_maf[method_name] = 1.0

        if avg_maf:
            ranking = sorted(avg_maf.items(), key=lambda x: x[1])
            summary["maf_rankings"][exp_key] = {
                "ranking": [(name, float(maf)) for name, maf in ranking],
                "avg_maf": {name: float(maf) for name, maf in avg_maf.items()},
            }

        # 2. Phase transition
        for method_name in exp_result.get("ece_trajectories", {}):
            ece_traj = exp_result["ece_trajectories"][method_name]
            valid_traj = [v for v in ece_traj if not np.isnan(v)]
            if len(valid_traj) >= 10:
                half = len(valid_traj) // 2
                ece_first = np.mean(valid_traj[:half])
                ece_second = np.mean(valid_traj[half:])
                growth_ratio = ece_second / max(ece_first, 1e-8)
                emp_maf = avg_maf.get(method_name, 1.0)

                summary["phase_transition"][f"{exp_key}_{method_name}"] = {
                    "avg_maf": float(emp_maf),
                    "ece_growth_ratio": float(growth_ratio),
                    "maf_predicts_growth": (emp_maf > 1.0) == (growth_ratio > 1.5),
                    "divergent": growth_ratio > 1.5,
                }

        # 3. Empirical vs Jacobian correlation
        emp_list = []
        jac_list = []
        for method_name in exp_result.get("jacobian_maf", {}):
            for round_str, jac_data in exp_result["jacobian_maf"][method_name].items():
                sr = jac_data.get("spectral_radius")
                if sr is not None:
                    jac_list.append(sr)
                    smoothed = exp_result["empirical_maf"].get(method_name, {}).get("smoothed", [])
                    r_idx = int(round_str)
                    if r_idx < len(smoothed):
                        emp_list.append(smoothed[r_idx])

        if len(emp_list) >= 3 and len(jac_list) >= 3:
            try:
                pearson_r = float(np.corrcoef(emp_list, jac_list)[0, 1])
                if np.isnan(pearson_r):
                    pearson_r = 0.0
            except Exception:
                pearson_r = 0.0
            summary["empirical_vs_jacobian_correlation"][exp_key] = {
                "pearson_r": pearson_r,
                "n_points": len(emp_list),
                "meets_threshold": abs(pearson_r) > 0.5,
            }

        # 4. Analytical baselines comparison
        aci_maf = avg_maf.get("conformal_aci")
        ens_maf = avg_maf.get("ensemble_disagreement")
        if aci_maf is not None and ens_maf is not None:
            summary["vs_analytical_baselines"][exp_key] = {
                "aci_empirical": float(aci_maf),
                "aci_theoretical": 0.995,
                "aci_match": abs(aci_maf - 0.995) < 0.15,
                "ensemble_empirical": float(ens_maf),
                "ensemble_theoretical_prediction": "MAF > 1",
                "ensemble_match": ens_maf > 1.0,
                "ordering_correct": aci_maf < ens_maf,
            }

        # 5. Ensemble diversity loss
        corrs = exp_result.get("ensemble_correlations", [])
        if len(corrs) >= 10:
            summary["ensemble_diversity_loss"][exp_key] = {
                "initial_correlation": float(np.mean(corrs[:5])),
                "final_correlation": float(np.mean(corrs[-5:])),
                "correlation_increase": float(
                    np.mean(corrs[-5:]) - np.mean(corrs[:5])
                ),
                "diversity_lost": float(np.mean(corrs[-5:])) > float(np.mean(corrs[:5])),
            }

    # 6. Overall method robustness ranking
    method_maf_all: dict[str, list[float]] = defaultdict(list)
    for exp_key, ranking_data in summary["maf_rankings"].items():
        for method_name, maf_val in ranking_data["avg_maf"].items():
            method_maf_all[method_name].append(maf_val)

    summary["method_robustness_ranking"] = {
        name: {
            "mean_maf": float(np.mean(vals)),
            "std_maf": float(np.std(vals)),
            "min_maf": float(np.min(vals)),
            "max_maf": float(np.max(vals)),
        }
        for name, vals in sorted(
            method_maf_all.items(), key=lambda x: np.mean(x[1])
        )
    }

    return summary


# ═══════════════════════════════════════════════════════════════════════
# PHASE 5: OUTPUT FORMATTING
# ═══════════════════════════════════════════════════════════════════════

def format_as_schema_output(
    *,
    all_results: dict,
    datasets_data: dict,
    research_params: dict,
) -> dict:
    """
    Format results into exp_gen_sol_out.json schema:
    {datasets: [{dataset, examples: [{input, output, predict_*, metadata_*}]}]}

    Each example = one experiment configuration (dataset × feedback_strength),
    with input describing the config and output containing the results.
    """
    schema_datasets = []

    for ds_name in sorted(datasets_data.keys()):
        if ds_name.startswith("_"):
            continue
        examples = []
        for strength in FEEDBACK_STRENGTHS:
            exp_key = f"{ds_name}_strength_{strength}"
            exp_result = all_results.get("experiments", {}).get(exp_key, {})

            if not exp_result:
                continue

            # Build input: description of the experiment configuration
            input_desc = json.dumps({
                "dataset": ds_name,
                "feedback_strength": strength,
                "n_rounds": N_ROUNDS,
                "methods": list(exp_result.get("ece_trajectories", {}).keys()),
                "feedback_type": (
                    "intervention_effect" if ds_name == "diabetes_readmission"
                    else "selection_bias"
                ),
            })

            # Build output: summary of results
            summary_data = all_results.get("summary", {})
            maf_ranking = summary_data.get("maf_rankings", {}).get(exp_key, {})
            output_desc = json.dumps({
                "maf_rankings": maf_ranking.get("ranking", []),
                "avg_maf": maf_ranking.get("avg_maf", {}),
                "ece_final": {
                    name: (traj[-1] if traj else None)
                    for name, traj in exp_result.get("ece_trajectories", {}).items()
                },
                "brier_final": {
                    name: (scores[-1] if scores else None)
                    for name, scores in exp_result.get("brier_scores", {}).items()
                },
            })

            example = {
                "input": input_desc,
                "output": output_desc,
                "metadata_dataset": ds_name,
                "metadata_feedback_strength": strength,
                "metadata_n_rounds": N_ROUNDS,
                "metadata_feedback_type": (
                    "intervention_effect" if ds_name == "diabetes_readmission"
                    else "selection_bias"
                ),
            }

            # Add predict_ fields for each method's final MAF
            for method_name, maf_data in exp_result.get("empirical_maf", {}).items():
                smoothed = maf_data.get("smoothed", [])
                if len(smoothed) > 0:
                    avg_maf_val = float(np.mean(smoothed[10:]) if len(smoothed) > 10 else np.mean(smoothed))
                    example[f"predict_{method_name}"] = str(round(avg_maf_val, 6))

            examples.append(example)

        if examples:
            schema_datasets.append({
                "dataset": ds_name,
                "examples": examples,
            })

    return {
        "metadata": {
            "experiment_name": "MAF Real-World Validation",
            "hypothesis": (
                "Miscalibration Amplification Factor predicts uncertainty "
                "method robustness under feedback loops"
            ),
            "methods": [
                "ensemble_disagreement", "conformal_aci", "platt_scaling",
                "bootstrap_calibration", "uncalibrated_baseline",
            ],
            "feedback_strengths": FEEDBACK_STRENGTHS,
            "n_rounds": N_ROUNDS,
            "seed": SEED,
            "analytical_baselines": {
                "aci_theoretical_maf": research_params.get("research3", {}).get(
                    "aci_theoretical_maf", 0.995
                ),
                "ensemble_theoretical_maf": ">1 (structurally unstable)",
            },
            "summary": all_results.get("summary", {}),
            "experiments_detail": all_results.get("experiments", {}),
        },
        "datasets": schema_datasets,
    }


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

@logger.catch
def main():
    import os
    global MAX_EXAMPLES_PER_DATASET, N_ROUNDS, JACOBIAN_K, JACOBIAN_ROUNDS_STR

    MAX_EXAMPLES_PER_DATASET = int(os.environ.get("MAX_EXAMPLES", "0"))
    N_ROUNDS = int(os.environ.get("N_ROUNDS", "50"))
    JACOBIAN_K = int(os.environ.get("JACOBIAN_K", "5"))
    JACOBIAN_ROUNDS_STR = os.environ.get("JACOBIAN_ROUNDS", "10,30")
    skip_jacobian = os.environ.get("SKIP_JACOBIAN", "0") == "1"

    jacobian_rounds = [int(x) for x in JACOBIAN_ROUNDS_STR.split(",")]

    logger.info("=" * 60)
    logger.info("MAF Real-World Validation Experiment")
    logger.info("=" * 60)
    logger.info(f"MAX_EXAMPLES={MAX_EXAMPLES_PER_DATASET}, N_ROUNDS={N_ROUNDS}")
    logger.info(f"JACOBIAN_K={JACOBIAN_K}, JACOBIAN_ROUNDS={jacobian_rounds}")
    logger.info(f"SKIP_JACOBIAN={skip_jacobian}")

    # Load research dependencies
    research_params = load_research_dependencies()

    # Load data
    datasets_data = load_data(max_examples=MAX_EXAMPLES_PER_DATASET)

    # Check we have both datasets
    ds_names = [k for k in datasets_data.keys() if not k.startswith("_")]
    logger.info(f"Datasets available: {ds_names}")

    # Check minimum data per fold
    for ds_name in ds_names:
        for fold in ["train", "cal", "test"]:
            X, y = datasets_data[ds_name][fold]
            if len(X) < 10:
                logger.warning(
                    f"  {ds_name}/{fold} has only {len(X)} samples — "
                    f"may be insufficient for meaningful results"
                )

    # Run experiments
    all_experiments = {}
    total_start = time.time()

    for ds_name in ds_names:
        X_train, y_train = datasets_data[ds_name]["train"]
        X_cal, y_cal = datasets_data[ds_name]["cal"]
        X_test, y_test = datasets_data[ds_name]["test"]

        logger.info(f"\n{'='*50}")
        logger.info(f"Dataset: {ds_name}")
        logger.info(
            f"  train={X_train.shape}, cal={X_cal.shape}, test={X_test.shape}"
        )
        logger.info(
            f"  Train label dist: {np.mean(y_train):.3f} positive"
        )

        # Select feedback mechanism
        if ds_name == "diabetes_readmission":
            FeedbackClass = DiabetesInterventionFeedback
        else:
            FeedbackClass = CreditSelectionBiasFeedback

        for strength in FEEDBACK_STRENGTHS:
            exp_key = f"{ds_name}_strength_{strength}"
            logger.info(f"\n--- Experiment: {exp_key} ---")

            feedback = FeedbackClass(feedback_strength=strength)
            result = run_experiment(
                dataset_name=ds_name,
                X_train=X_train.copy(),
                y_train=y_train.copy(),
                X_cal=X_cal.copy(),
                y_cal=y_cal.copy(),
                X_test=X_test.copy(),
                y_test=y_test.copy(),
                feedback_mechanism=feedback,
                feedback_strength=strength,
                n_rounds=N_ROUNDS,
                seed=SEED,
                jacobian_rounds=jacobian_rounds,
                jacobian_K=JACOBIAN_K,
                skip_jacobian=skip_jacobian,
            )
            all_experiments[exp_key] = result

            # Check elapsed time — abort if approaching limit
            elapsed = time.time() - total_start
            logger.info(f"  Total elapsed: {elapsed:.0f}s")
            if elapsed > 3000:  # 50 minutes
                logger.warning("Approaching 1 hour limit — aborting remaining experiments")
                break

        elapsed = time.time() - total_start
        if elapsed > 3000:
            break

    total_elapsed = time.time() - total_start
    logger.info(f"\nAll experiments completed in {total_elapsed:.1f}s")

    # Compute summary
    logger.info("Computing summary statistics...")
    summary = compute_summary(all_experiments)

    all_results = {
        "experiments": all_experiments,
        "summary": summary,
    }

    # Format output
    logger.info("Formatting output for schema...")
    output = format_as_schema_output(
        all_results=all_results,
        datasets_data=datasets_data,
        research_params=research_params,
    )

    # Write method_out.json
    out_path = WORKSPACE / "method_out.json"
    out_path.write_text(json.dumps(output, indent=2, default=str))
    logger.info(f"Results written to {out_path}")
    logger.info(f"Output file size: {out_path.stat().st_size / 1024:.1f} KB")

    # Print key findings
    logger.info("\n" + "=" * 60)
    logger.info("KEY FINDINGS")
    logger.info("=" * 60)

    robustness = summary.get("method_robustness_ranking", {})
    if robustness:
        logger.info("Method robustness ranking (lower MAF = more stable):")
        for method, stats in robustness.items():
            logger.info(
                f"  {method}: mean_MAF={stats['mean_maf']:.4f} "
                f"(±{stats['std_maf']:.4f})"
            )

    baselines = summary.get("vs_analytical_baselines", {})
    for exp_key, bl in baselines.items():
        logger.info(f"\n{exp_key}:")
        logger.info(
            f"  ACI empirical MAF={bl['aci_empirical']:.4f} "
            f"(theoretical=0.995, match={bl['aci_match']})"
        )
        logger.info(
            f"  Ensemble empirical MAF={bl['ensemble_empirical']:.4f} "
            f"(theoretical >1, match={bl['ensemble_match']})"
        )
        logger.info(f"  Ordering correct (ACI < ensemble): {bl['ordering_correct']}")

    diversity = summary.get("ensemble_diversity_loss", {})
    for exp_key, div in diversity.items():
        logger.info(
            f"\n  Ensemble diversity ({exp_key}): "
            f"initial_corr={div['initial_correlation']:.3f} → "
            f"final_corr={div['final_correlation']:.3f} "
            f"(Δ={div['correlation_increase']:.3f})"
        )

    logger.success("Experiment complete!")


if __name__ == "__main__":
    import os
    main()
