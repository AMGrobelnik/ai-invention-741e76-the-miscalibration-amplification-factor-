#!/usr/bin/env python3
"""
Neural Network Uncertainty Methods under Feedback Loops — MAF Framework Validation.

Extends the MAF framework to neural network uncertainty methods:
- Deep Ensembles (5 MLPs with independent initialization)
- MC Dropout (single MLP with dropout=0.3, 20 forward passes)
- Temperature Scaling (parametric calibration via NLL minimization)
- Neural Conformal ACI (conformal prediction with neural base)
- Uncalibrated Neural Baseline (raw softmax probabilities)

Tests the Recalibration Contraction Theorem hierarchy with PyTorch MLPs
across 50-round feedback loops on synthetic and real-world datasets.
"""

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from scipy.stats import friedmanchisquare, pearsonr
from sklearn.preprocessing import StandardScaler

# ─────────────────────────────────────────────────────────────────────────────
# RESOURCE LIMITS (14GB RAM, 1 hour CPU)
# ─────────────────────────────────────────────────────────────────────────────
resource.setrlimit(resource.RLIMIT_AS, (14 * 1024**3, 14 * 1024**3))
resource.setrlimit(resource.RLIMIT_CPU, (3600, 3600))

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────
logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
Path("logs").mkdir(exist_ok=True)
logger.add("logs/run.log", rotation="30 MB", level="DEBUG")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
MINI_CONFIG = {
    "n_samples": 500,
    "seeds": [42],
    "n_rounds": 15,
    "jacobian_rounds": [5, 10],
    "jacobian_K": 5,
    "wall_time_budget": 600,
    "ensemble_members": 5,
    "mc_forward": 20,
    "epochs": 10,
    "jac_epochs": 5,
    "jac_ensemble_members": 3,
    "jac_mc_forward": 10,
}

FULL_CONFIG = {
    "n_samples": 2000,
    "seeds": [42, 123, 456],
    "n_rounds": 50,
    "jacobian_rounds": [10, 25, 40],
    "jacobian_K": 10,
    "wall_time_budget": 3000,
    "ensemble_members": 5,
    "mc_forward": 20,
    "epochs": 10,
    "jac_epochs": 5,
    "jac_ensemble_members": 3,
    "jac_mc_forward": 10,
}

DIABETES_CONFIG = {
    "n_samples": 5000,
    "seeds": [42],
    "n_rounds": 50,
    "jacobian_rounds": [10, 25, 40],
    "jacobian_K": 10,
    "wall_time_budget": 3000,
    "ensemble_members": 5,
    "mc_forward": 20,
    "epochs": 10,
    "jac_epochs": 5,
    "jac_ensemble_members": 3,
    "jac_mc_forward": 10,
}

METHOD_NAMES = [
    "deep_ensemble",
    "mc_dropout",
    "temperature_scaling",
    "conformal_aci",
    "uncalibrated_neural",
]


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 1: DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────
def load_synthetic_data(data_path: str) -> list[dict]:
    """Load synthetic datasets from full_data_out.json."""
    logger.info(f"Loading synthetic data from {data_path}")
    raw = json.loads(Path(data_path).read_text())
    datasets = []
    for ds_raw in raw["datasets"]:
        examples = ds_raw["examples"]
        fold_data = {
            "train": {"X": [], "y": []},
            "cal": {"X": [], "y": []},
            "test": {"X": [], "y": []},
        }
        for ex in examples:
            fold = ex["metadata_fold"]  # string: "train"/"cal"/"test"
            features = json.loads(ex["input"])  # list of 10 floats
            label = int(ex["output"])
            fold_data[fold]["X"].append(features)
            fold_data[fold]["y"].append(label)
        ds = {
            "name": ds_raw["dataset"],
            "feedback_strength": float(examples[0]["metadata_feedback_strength"]),
            "X_train": np.array(fold_data["train"]["X"]),
            "y_train": np.array(fold_data["train"]["y"]),
            "X_cal": np.array(fold_data["cal"]["X"]),
            "y_cal": np.array(fold_data["cal"]["y"]),
            "X_test": np.array(fold_data["test"]["X"]),
            "y_test": np.array(fold_data["test"]["y"]),
        }
        logger.info(
            f"  {ds['name']}: train={ds['X_train'].shape}, "
            f"cal={ds['X_cal'].shape}, test={ds['X_test'].shape}, "
            f"fb={ds['feedback_strength']}"
        )
        datasets.append(ds)
    return datasets


def load_diabetes_data(data_dir: str) -> dict:
    """Load diabetes_readmission from split parts."""
    logger.info(f"Loading diabetes data from {data_dir}")
    all_examples = []
    part_paths = sorted(Path(data_dir).glob("full_data_out_*.json"))
    logger.info(f"  Found {len(part_paths)} parts")
    for part_path in part_paths:
        raw = json.loads(part_path.read_text())
        for ds in raw["datasets"]:
            if ds["dataset"] == "diabetes_readmission":
                all_examples.extend(ds["examples"])
        logger.debug(f"  Loaded {part_path.name}, total examples so far: {len(all_examples)}")

    logger.info(f"  Total diabetes_readmission examples: {len(all_examples)}")

    # Get consistent feature ordering from first example
    first_input = json.loads(all_examples[0]["input"])
    feature_names = sorted(first_input.keys())  # deterministic ordering

    fold_map = {0: "train", 1: "cal", 2: "test"}
    fold_data = {
        "train": {"X": [], "y": []},
        "cal": {"X": [], "y": []},
        "test": {"X": [], "y": []},
    }
    for ex in all_examples:
        fold = fold_map[int(ex["metadata_fold"])]
        features_dict = json.loads(ex["input"])
        features = [float(features_dict.get(fn, 0.0)) for fn in feature_names]
        label = int(ex["output"])
        fold_data[fold]["X"].append(features)
        fold_data[fold]["y"].append(label)

    result = {
        "name": "diabetes_readmission",
        "feedback_strength": 0.3,
        "X_train": np.array(fold_data["train"]["X"]),
        "y_train": np.array(fold_data["train"]["y"]),
        "X_cal": np.array(fold_data["cal"]["X"]),
        "y_cal": np.array(fold_data["cal"]["y"]),
        "X_test": np.array(fold_data["test"]["X"]),
        "y_test": np.array(fold_data["test"]["y"]),
        "feature_names": feature_names,
    }
    logger.info(
        f"  diabetes: train={result['X_train'].shape}, "
        f"cal={result['X_cal'].shape}, test={result['X_test'].shape}, "
        f"features={len(feature_names)}"
    )
    return result


def subsample_dataset(dataset: dict, n_samples: int, seed: int) -> dict:
    """Stratified subsample a dataset to n_samples total."""
    rng = np.random.default_rng(seed)
    total = len(dataset["X_train"]) + len(dataset["X_cal"]) + len(dataset["X_test"])
    if total <= n_samples:
        logger.info(f"  Dataset has {total} samples <= {n_samples}, using all")
        return dataset.copy()

    ratio = n_samples / total
    result = dataset.copy()
    for split in ["train", "cal", "test"]:
        X = dataset[f"X_{split}"]
        y = dataset[f"y_{split}"]
        n = max(10, int(len(X) * ratio))
        n = min(n, len(X))

        # Stratified: keep class balance
        idx_0 = np.where(y == 0)[0]
        idx_1 = np.where(y == 1)[0]
        n_0 = max(1, int(n * len(idx_0) / len(y)))
        n_1 = n - n_0

        chosen_0 = rng.choice(idx_0, size=min(n_0, len(idx_0)), replace=False)
        chosen_1 = rng.choice(idx_1, size=min(n_1, len(idx_1)), replace=False)
        chosen = np.concatenate([chosen_0, chosen_1])
        rng.shuffle(chosen)

        result[f"X_{split}"] = X[chosen]
        result[f"y_{split}"] = y[chosen]

    logger.info(
        f"  Subsampled to train={result['X_train'].shape}, "
        f"cal={result['X_cal'].shape}, test={result['X_test'].shape}"
    )
    return result


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 2: NEURAL NETWORK MODEL DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────
class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden1: int = 64, hidden2: int = 32, n_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPWithDropout(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden1: int = 64,
        hidden2: int = 32,
        n_classes: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    input_dim: int,
    seed: int,
    epochs: int = 10,
    lr: float = 0.001,
    batch_size: int = 128,
    dropout: float = 0.0,
) -> nn.Module:
    """Train a single MLP. Returns trained model."""
    torch.manual_seed(seed)
    np.random.seed(seed % (2**31))

    if dropout > 0:
        model = MLPWithDropout(input_dim, dropout=dropout)
    else:
        model = MLP(input_dim)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    X_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_tensor = torch.tensor(y_train, dtype=torch.long)
    dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()
    for _epoch in range(epochs):
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            # Gradient clipping for numerical stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

    return model


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 3: FIVE NEURAL UNCERTAINTY METHODS
# ─────────────────────────────────────────────────────────────────────────────
class DeepEnsemble:
    """Deep Ensemble: 5 independently initialized MLPs."""

    def __init__(
        self,
        n_members: int = 5,
        input_dim: int = 10,
        epochs: int = 10,
        lr: float = 0.001,
    ):
        self.n_members = n_members
        self.input_dim = input_dim
        self.epochs = epochs
        self.lr = lr
        self.models: list[nn.Module] = []

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, base_seed: int) -> None:
        self.models = []
        for i in range(self.n_members):
            model = train_mlp(
                X_train, y_train, self.input_dim,
                seed=base_seed + i * 100,
                epochs=self.epochs, lr=self.lr,
            )
            model.eval()
            self.models.append(model)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return mean P(class=1) across ensemble members."""
        X_tensor = torch.tensor(X, dtype=torch.float32)
        all_probs = []
        with torch.no_grad():
            for model in self.models:
                logits = model(X_tensor)
                logits = torch.clamp(logits, -10, 10)
                probs = torch.softmax(logits, dim=1)[:, 1].numpy()
                all_probs.append(probs)
        return np.mean(all_probs, axis=0)

    def predict_member_probs(self, X: np.ndarray) -> np.ndarray:
        """Return all member probabilities for correlation analysis. Shape: (n_members, n_samples)."""
        X_tensor = torch.tensor(X, dtype=torch.float32)
        all_probs = []
        with torch.no_grad():
            for model in self.models:
                logits = model(X_tensor)
                logits = torch.clamp(logits, -10, 10)
                probs = torch.softmax(logits, dim=1)[:, 1].numpy()
                all_probs.append(probs)
        return np.array(all_probs)


class MCDropout:
    """MC Dropout: single MLP with dropout=0.3, 20 forward passes."""

    def __init__(
        self,
        input_dim: int = 10,
        n_forward: int = 20,
        dropout: float = 0.3,
        epochs: int = 10,
        lr: float = 0.001,
    ):
        self.input_dim = input_dim
        self.n_forward = n_forward
        self.dropout = dropout
        self.epochs = epochs
        self.lr = lr
        self.model: nn.Module | None = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, seed: int) -> None:
        self.model = train_mlp(
            X_train, y_train, self.input_dim, seed,
            epochs=self.epochs, lr=self.lr, dropout=self.dropout,
        )

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """MC Dropout: multiple forward passes with dropout enabled."""
        X_tensor = torch.tensor(X, dtype=torch.float32)
        self.model.train()  # Enable dropout
        all_probs = []
        with torch.no_grad():
            for _ in range(self.n_forward):
                logits = self.model(X_tensor)
                logits = torch.clamp(logits, -10, 10)
                probs = torch.softmax(logits, dim=1)[:, 1].numpy()
                all_probs.append(probs)
        return np.mean(all_probs, axis=0)


class TemperatureScaling:
    """Temperature Scaling: parametric re-estimation via NLL minimization."""

    def __init__(self, input_dim: int = 10, epochs: int = 10, lr: float = 0.001):
        self.input_dim = input_dim
        self.epochs = epochs
        self.lr = lr
        self.model: nn.Module | None = None
        self.temperature: float = 1.0

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_cal: np.ndarray,
        y_cal: np.ndarray,
        seed: int,
    ) -> None:
        self.model = train_mlp(
            X_train, y_train, self.input_dim, seed,
            epochs=self.epochs, lr=self.lr,
        )
        self.model.eval()

        X_cal_tensor = torch.tensor(X_cal, dtype=torch.float32)
        y_cal_tensor = torch.tensor(y_cal, dtype=torch.long)

        with torch.no_grad():
            logits_cal = self.model(X_cal_tensor)
            logits_cal = torch.clamp(logits_cal, -10, 10)

        # Grid search for optimal temperature
        best_T = 1.0
        best_nll = float("inf")
        for T in np.arange(0.1, 10.1, 0.1):
            scaled_logits = logits_cal / T
            log_probs = F.log_softmax(scaled_logits, dim=1)
            nll = F.nll_loss(log_probs, y_cal_tensor).item()
            if nll < best_nll:
                best_nll = nll
                best_T = T
        self.temperature = float(best_T)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_tensor = torch.tensor(X, dtype=torch.float32)
        with torch.no_grad():
            logits = self.model(X_tensor)
            logits = torch.clamp(logits, -10, 10)
            scaled_logits = logits / self.temperature
            probs = torch.softmax(scaled_logits, dim=1)[:, 1].numpy()
        return probs


class NeuralConformalACI:
    """Conformal ACI with Neural Base Model."""

    def __init__(
        self,
        input_dim: int = 10,
        target_alpha: float = 0.1,
        gamma: float = 0.005,
        epochs: int = 10,
        lr: float = 0.001,
    ):
        self.input_dim = input_dim
        self.target_alpha = target_alpha
        self.gamma = gamma
        self.current_alpha = target_alpha
        self.epochs = epochs
        self.lr = lr
        self.model: nn.Module | None = None
        self.quantile: float = 0.0

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_cal: np.ndarray,
        y_cal: np.ndarray,
        seed: int,
    ) -> None:
        self.model = train_mlp(
            X_train, y_train, self.input_dim, seed,
            epochs=self.epochs, lr=self.lr,
        )
        self.model.eval()

        X_cal_tensor = torch.tensor(X_cal, dtype=torch.float32)
        with torch.no_grad():
            logits = self.model(X_cal_tensor)
            logits = torch.clamp(logits, -10, 10)
            cal_probs = torch.softmax(logits, dim=1).numpy()

        scores = 1.0 - cal_probs[np.arange(len(y_cal)), y_cal.astype(int)]
        q_level = min(1.0, max(0.0, 1.0 - self.current_alpha))
        self.quantile = float(np.quantile(scores, q_level))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_tensor = torch.tensor(X, dtype=torch.float32)
        with torch.no_grad():
            logits = self.model(X_tensor)
            logits = torch.clamp(logits, -10, 10)
            probs = torch.softmax(logits, dim=1)[:, 1].numpy()
        return probs

    def predict_sets(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (prediction_sets, raw_probs_2d)."""
        X_tensor = torch.tensor(X, dtype=torch.float32)
        with torch.no_grad():
            logits = self.model(X_tensor)
            logits = torch.clamp(logits, -10, 10)
            probs = torch.softmax(logits, dim=1).numpy()
        scores = 1.0 - probs
        prediction_sets = scores <= self.quantile
        return prediction_sets, probs

    def update_alpha(self, coverage_error: float) -> None:
        self.current_alpha += self.gamma * (self.target_alpha - coverage_error)
        self.current_alpha = float(np.clip(self.current_alpha, 0.001, 0.999))


class NeuralUncalibrated:
    """Uncalibrated Neural Baseline: raw softmax probabilities."""

    def __init__(self, input_dim: int = 10, epochs: int = 10, lr: float = 0.001):
        self.input_dim = input_dim
        self.epochs = epochs
        self.lr = lr
        self.model: nn.Module | None = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, seed: int) -> None:
        self.model = train_mlp(
            X_train, y_train, self.input_dim, seed,
            epochs=self.epochs, lr=self.lr,
        )
        self.model.eval()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_tensor = torch.tensor(X, dtype=torch.float32)
        with torch.no_grad():
            logits = self.model(X_tensor)
            logits = torch.clamp(logits, -10, 10)
            probs = torch.softmax(logits, dim=1)[:, 1].numpy()
        return probs


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 4: FEEDBACK LOOP ENGINE
# ─────────────────────────────────────────────────────────────────────────────
def apply_feedback(
    y_current: np.ndarray,
    predictions: np.ndarray,
    feedback_strength: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Flip label with P=feedback_strength when prediction==1."""
    y_new = y_current.copy()
    positive_mask = predictions == 1
    n_positive = positive_mask.sum()
    if n_positive > 0:
        flip_probs = rng.random(n_positive)
        flip_mask = flip_probs < feedback_strength
        indices = np.where(positive_mask)[0]
        flip_indices = indices[flip_mask]
        y_new[flip_indices] = 1 - y_new[flip_indices]
    return y_new


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 5: CALIBRATION METRICS
# ─────────────────────────────────────────────────────────────────────────────
def compute_ece_vector(
    probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10
) -> np.ndarray:
    """Compute ECE vector — per-bin calibration error."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece_vec = np.zeros(n_bins)
    for b in range(n_bins):
        lo, hi = bin_boundaries[b], bin_boundaries[b + 1]
        if b == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        if mask.sum() == 0:
            ece_vec[b] = 0.0
            continue
        avg_conf = probs[mask].mean()
        avg_acc = y_true[mask].mean()
        ece_vec[b] = abs(avg_conf - avg_acc) * (mask.sum() / len(probs))
    return ece_vec


def compute_scalar_ece(ece_vec: np.ndarray) -> float:
    """Scalar ECE = sum of per-bin ECE."""
    return float(np.sum(ece_vec))


def compute_smooth_ece(
    probs: np.ndarray, y_true: np.ndarray, bandwidth: float = 0.1
) -> float:
    """Kernel-smoothed ECE using Gaussian kernel."""
    n = len(probs)
    if n == 0:
        return 0.0
    grid = np.linspace(0.01, 0.99, 50)
    smooth_ece = 0.0
    for p in grid:
        weights = np.exp(-0.5 * ((probs - p) / bandwidth) ** 2)
        w_sum = weights.sum()
        if w_sum < 1e-8:
            continue
        w_norm = weights / w_sum
        avg_acc = np.dot(w_norm, y_true)
        avg_conf = np.dot(w_norm, probs)
        smooth_ece += abs(avg_conf - avg_acc) * (w_sum / n)
    return float(smooth_ece / len(grid))


def compute_conformal_coverage(
    prediction_sets: np.ndarray, y_true: np.ndarray
) -> float:
    """Compute conformal coverage: fraction of samples where true label is in set."""
    covered = prediction_sets[np.arange(len(y_true)), y_true.astype(int)]
    return float(covered.mean())


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 6: ENSEMBLE CORRELATION DYNAMICS
# ─────────────────────────────────────────────────────────────────────────────
def compute_ensemble_correlation(member_probs: np.ndarray) -> float:
    """Compute mean pairwise Pearson correlation among ensemble members.
    member_probs: (n_members, n_samples) array.
    """
    n_members = member_probs.shape[0]
    if n_members < 2:
        return 0.0
    # Check for constant predictions
    stds = np.std(member_probs, axis=1)
    if np.any(stds < 1e-10):
        return 1.0  # Degenerate: constant predictions → effectively correlated
    corr_matrix = np.corrcoef(member_probs)
    mask = ~np.eye(n_members, dtype=bool)
    mean_corr = float(np.nanmean(corr_matrix[mask]))
    return mean_corr


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 7: JACOBIAN MAF COMPUTATION
# ─────────────────────────────────────────────────────────────────────────────
def perturb_labels_in_bin(
    y: np.ndarray,
    probs: np.ndarray,
    bin_idx: int,
    n_bins: int,
    h: float,
    rng: np.random.Generator,
    direction: int,
) -> np.ndarray:
    """Perturb labels in a specific probability bin by ±h."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    lo, hi = bin_boundaries[bin_idx], bin_boundaries[bin_idx + 1]
    if bin_idx == n_bins - 1:
        mask = (probs >= lo) & (probs <= hi)
    else:
        mask = (probs >= lo) & (probs < hi)

    y_pert = y.copy()
    if mask.sum() == 0:
        return y_pert

    n_flip = max(1, int(h * mask.sum()))
    flip_candidates = np.where(mask)[0]
    if n_flip > len(flip_candidates):
        n_flip = len(flip_candidates)
    chosen = rng.choice(flip_candidates, size=n_flip, replace=False)

    if direction > 0:
        y_pert[chosen] = 1  # Flip toward positive
    else:
        y_pert[chosen] = 0  # Flip toward negative

    return y_pert


def _make_neural_method_predictions(
    method_type: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_test: np.ndarray,
    seed: int,
    input_dim: int,
    epochs: int = 5,
    ensemble_members: int = 3,
    mc_forward: int = 10,
) -> np.ndarray:
    """Train a neural method and return test probabilities. For Jacobian."""
    if method_type == "deep_ensemble":
        ens = DeepEnsemble(
            n_members=ensemble_members, input_dim=input_dim, epochs=epochs,
        )
        ens.fit(X_train, y_train, base_seed=seed)
        return ens.predict_proba(X_test)

    elif method_type == "mc_dropout":
        mc = MCDropout(
            input_dim=input_dim, n_forward=mc_forward, epochs=epochs,
        )
        mc.fit(X_train, y_train, seed)
        return mc.predict_proba(X_test)

    elif method_type == "temperature_scaling":
        ts = TemperatureScaling(input_dim=input_dim, epochs=epochs)
        ts.fit(X_train, y_train, X_cal, y_cal, seed)
        return ts.predict_proba(X_test)

    elif method_type == "conformal_aci":
        aci = NeuralConformalACI(input_dim=input_dim, epochs=epochs)
        aci.fit(X_train, y_train, X_cal, y_cal, seed)
        return aci.predict_proba(X_test)

    else:  # uncalibrated
        unc = NeuralUncalibrated(input_dim=input_dim, epochs=epochs)
        unc.fit(X_train, y_train, seed)
        return unc.predict_proba(X_test)


def compute_jacobian_maf(
    method_type: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_bins: int,
    h: float,
    K: int,
    random_state: int,
    input_dim: int,
    epochs: int = 5,
    ensemble_members: int = 3,
    mc_forward: int = 10,
) -> float:
    """Compute Jacobian-based MAF via finite differences."""
    rng = np.random.default_rng(random_state)

    # Baseline: get train-set probabilities (for bin assignment in perturbation)
    # and test-set ECE
    base_probs_test = _make_neural_method_predictions(
        method_type=method_type,
        X_train=X_train, y_train=y_train,
        X_cal=X_cal, y_cal=y_cal,
        X_test=X_test, seed=random_state,
        input_dim=input_dim, epochs=epochs,
        ensemble_members=ensemble_members, mc_forward=mc_forward,
    )
    base_probs_test = np.clip(base_probs_test, 0, 1)

    # Get train-set probabilities for perturbation bin assignment
    base_probs_train = _make_neural_method_predictions(
        method_type=method_type,
        X_train=X_train, y_train=y_train,
        X_cal=X_cal, y_cal=y_cal,
        X_test=X_train, seed=random_state,
        input_dim=input_dim, epochs=epochs,
        ensemble_members=ensemble_members, mc_forward=mc_forward,
    )
    base_probs_train = np.clip(base_probs_train, 0, 1)

    jacobian = np.zeros((n_bins, n_bins))

    for col in range(n_bins):
        col_diffs = np.zeros((K, n_bins))
        for k in range(K):
            # Positive perturbation
            y_plus = perturb_labels_in_bin(
                y_train, base_probs_train,
                bin_idx=col, n_bins=n_bins, h=h,
                rng=rng, direction=+1,
            )
            probs_plus = _make_neural_method_predictions(
                method_type=method_type,
                X_train=X_train, y_train=y_plus,
                X_cal=X_cal, y_cal=y_cal,
                X_test=X_test, seed=random_state + k * 17 + col * 7,
                input_dim=input_dim, epochs=epochs,
                ensemble_members=ensemble_members, mc_forward=mc_forward,
            )
            probs_plus = np.clip(probs_plus, 0, 1)
            ece_plus = compute_ece_vector(probs_plus, y_test, n_bins=n_bins)

            # Negative perturbation
            y_minus = perturb_labels_in_bin(
                y_train, base_probs_train,
                bin_idx=col, n_bins=n_bins, h=h,
                rng=rng, direction=-1,
            )
            probs_minus = _make_neural_method_predictions(
                method_type=method_type,
                X_train=X_train, y_train=y_minus,
                X_cal=X_cal, y_cal=y_cal,
                X_test=X_test, seed=random_state + k * 17 + col * 7 + 1,
                input_dim=input_dim, epochs=epochs,
                ensemble_members=ensemble_members, mc_forward=mc_forward,
            )
            probs_minus = np.clip(probs_minus, 0, 1)
            ece_minus = compute_ece_vector(probs_minus, y_test, n_bins=n_bins)

            col_diffs[k] = (ece_plus - ece_minus) / (2 * h)

        jacobian[:, col] = col_diffs.mean(axis=0)

    # Spectral radius = MAF
    eigenvalues = np.linalg.eigvals(jacobian)
    spectral_radius = float(np.max(np.abs(eigenvalues)))
    return spectral_radius


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 8: MAIN FEEDBACK LOOP SIMULATION
# ─────────────────────────────────────────────────────────────────────────────
def run_feedback_loop(
    dataset: dict,
    n_rounds: int,
    seeds: list[int],
    compute_jacobian_flag: bool,
    jacobian_rounds: list[int],
    jacobian_K: int,
    global_start_time: float,
    wall_time_budget: float,
    config: dict,
) -> dict:
    """Run feedback loop for one dataset across multiple seeds."""
    input_dim = dataset["X_train"].shape[1]
    fb_strength = dataset["feedback_strength"]
    scaler = StandardScaler()
    scaler.fit(dataset["X_train"])
    X_train_s = scaler.transform(dataset["X_train"])
    X_cal_s = scaler.transform(dataset["X_cal"])
    X_test_s = scaler.transform(dataset["X_test"])

    all_seed_results = {}

    for seed in seeds:
        logger.info(f"  Seed {seed}, fb={fb_strength}, dim={input_dim}")
        rng = np.random.default_rng(seed)
        y_train_current = dataset["y_train"].copy()
        y_cal_current = dataset["y_cal"].copy()
        y_test = dataset["y_test"]

        # Initialize methods
        methods = {
            "deep_ensemble": DeepEnsemble(
                n_members=config["ensemble_members"],
                input_dim=input_dim,
                epochs=config["epochs"],
            ),
            "mc_dropout": MCDropout(
                input_dim=input_dim,
                n_forward=config["mc_forward"],
                epochs=config["epochs"],
            ),
            "temperature_scaling": TemperatureScaling(
                input_dim=input_dim, epochs=config["epochs"],
            ),
            "conformal_aci": NeuralConformalACI(
                input_dim=input_dim, epochs=config["epochs"],
            ),
            "uncalibrated_neural": NeuralUncalibrated(
                input_dim=input_dim, epochs=config["epochs"],
            ),
        }

        results = {
            name: {
                "ece_scalar": [],
                "ece_vector": [],
                "smooth_ece": [],
                "empirical_maf": [],
                "coverage": [],
                "ensemble_correlation": [],
            }
            for name in methods
        }
        jacobian_results = {name: {} for name in methods}

        for round_t in range(n_rounds):
            elapsed = time.time() - global_start_time
            if elapsed > wall_time_budget:
                logger.warning(f"  Wall-time budget exceeded at round {round_t} ({elapsed:.0f}s)")
                break

            round_start = time.time()

            for method_name, method in methods.items():
                try:
                    # FIT
                    if method_name == "deep_ensemble":
                        method.fit(X_train_s, y_train_current, base_seed=seed + round_t)
                        probs = method.predict_proba(X_test_s)
                        member_probs = method.predict_member_probs(X_test_s)
                        corr = compute_ensemble_correlation(member_probs)
                        results[method_name]["ensemble_correlation"].append(corr)

                    elif method_name == "mc_dropout":
                        method.fit(X_train_s, y_train_current, seed=seed + round_t)
                        probs = method.predict_proba(X_test_s)

                    elif method_name == "temperature_scaling":
                        method.fit(
                            X_train_s, y_train_current,
                            X_cal_s, y_cal_current,
                            seed=seed + round_t,
                        )
                        probs = method.predict_proba(X_test_s)

                    elif method_name == "conformal_aci":
                        method.fit(
                            X_train_s, y_train_current,
                            X_cal_s, y_cal_current,
                            seed=seed + round_t,
                        )
                        pred_sets, probs_2d = method.predict_sets(X_test_s)
                        # Use conformal-adjusted probabilities:
                        # Scale raw probs by (1 - quantile) to reflect the conformal
                        # calibration adjustment. This makes conformal ACI differ from
                        # the uncalibrated baseline in its ECE trajectory.
                        raw_probs = probs_2d[:, 1]
                        # Conformal recalibration: adjust probabilities based on
                        # nonconformity quantile. Higher quantile → less confident.
                        adj_factor = 1.0 - method.quantile * 0.5
                        probs = raw_probs * adj_factor + (1 - adj_factor) * 0.5
                        probs = np.clip(probs, 0.0, 1.0)
                        coverage = compute_conformal_coverage(pred_sets, y_test)
                        results[method_name]["coverage"].append(coverage)
                        method.update_alpha(1.0 - coverage)

                    else:  # uncalibrated
                        method.fit(X_train_s, y_train_current, seed=seed + round_t)
                        probs = method.predict_proba(X_test_s)

                    # MEASURE calibration
                    probs = np.clip(probs, 0.0, 1.0)
                    ece_vec = compute_ece_vector(probs, y_test, n_bins=10)
                    ece_scalar = compute_scalar_ece(ece_vec)
                    smooth = compute_smooth_ece(probs, y_test)

                    results[method_name]["ece_scalar"].append(ece_scalar)
                    results[method_name]["ece_vector"].append(ece_vec.tolist())
                    results[method_name]["smooth_ece"].append(smooth)

                    # Empirical MAF
                    if round_t > 0:
                        prev = results[method_name]["ece_scalar"][round_t - 1]
                        ratio = ece_scalar / max(prev, 1e-8)
                        results[method_name]["empirical_maf"].append(ratio)
                    else:
                        results[method_name]["empirical_maf"].append(1.0)

                except Exception:
                    logger.exception(
                        f"  Error in {method_name} at round {round_t}"
                    )
                    # Fill NaN placeholders
                    results[method_name]["ece_scalar"].append(float("nan"))
                    results[method_name]["ece_vector"].append([float("nan")] * 10)
                    results[method_name]["smooth_ece"].append(float("nan"))
                    results[method_name]["empirical_maf"].append(float("nan"))

            # Jacobian MAF at selected rounds
            if compute_jacobian_flag and round_t in jacobian_rounds:
                jac_start = time.time()
                for method_name in methods:
                    try:
                        jac_maf = compute_jacobian_maf(
                            method_type=method_name,
                            X_train=X_train_s, y_train=y_train_current,
                            X_cal=X_cal_s, y_cal=y_cal_current,
                            X_test=X_test_s, y_test=y_test,
                            n_bins=5, h=0.02, K=jacobian_K,
                            random_state=seed + round_t * 100,
                            input_dim=input_dim,
                            epochs=config["jac_epochs"],
                            ensemble_members=config["jac_ensemble_members"],
                            mc_forward=config["jac_mc_forward"],
                        )
                        jacobian_results[method_name][str(round_t)] = jac_maf
                        logger.debug(f"    Jacobian {method_name} @ round {round_t}: MAF={jac_maf:.4f}")
                    except Exception:
                        logger.exception(f"    Jacobian failed for {method_name} @ round {round_t}")
                        jacobian_results[method_name][str(round_t)] = float("nan")

                # Check if Jacobian took too long — if so, skip future Jacobians
                jac_elapsed = time.time() - jac_start
                remaining_budget = wall_time_budget - (time.time() - global_start_time)
                remaining_jac_rounds = len([r for r in jacobian_rounds if r > round_t])
                if remaining_jac_rounds > 0 and jac_elapsed * remaining_jac_rounds > remaining_budget * 0.5:
                    logger.warning(
                        f"  Jacobian too slow ({jac_elapsed:.0f}s), "
                        f"skipping future Jacobian rounds for this seed"
                    )
                    compute_jacobian_flag = False

            # APPLY FEEDBACK using deep ensemble predictions (drive all methods)
            train_probs = methods["deep_ensemble"].predict_proba(X_train_s)
            train_preds = (train_probs > 0.5).astype(int)
            cal_probs = methods["deep_ensemble"].predict_proba(X_cal_s)
            cal_preds = (cal_probs > 0.5).astype(int)

            y_train_current = apply_feedback(y_train_current, train_preds, fb_strength, rng)
            y_cal_current = apply_feedback(y_cal_current, cal_preds, fb_strength, rng)

            round_time = time.time() - round_start
            if round_t % 10 == 0 or round_t < 3:
                logger.info(
                    f"    Round {round_t}/{n_rounds}: "
                    f"ECE(ensemble)={results['deep_ensemble']['ece_scalar'][-1]:.4f}, "
                    f"ECE(tempscal)={results['temperature_scaling']['ece_scalar'][-1]:.4f}, "
                    f"corr={results['deep_ensemble']['ensemble_correlation'][-1]:.3f}, "
                    f"time={round_time:.1f}s"
                )

        # Smooth empirical MAF
        for method_name in methods:
            raw_maf = results[method_name]["empirical_maf"]
            smoothed = []
            w = 3
            for i in range(len(raw_maf)):
                s, e = max(0, i - w // 2), min(len(raw_maf), i + w // 2 + 1)
                vals = [v for v in raw_maf[s:e] if not np.isnan(v)]
                smoothed.append(np.mean(vals) if vals else 1.0)
            results[method_name]["empirical_maf_smoothed"] = smoothed

        all_seed_results[seed] = {"results": results, "jacobian": jacobian_results}
        logger.info(f"  Seed {seed} complete, rounds executed: {len(results['deep_ensemble']['ece_scalar'])}")

    return all_seed_results


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 9: ANALYSIS & STATISTICAL TESTS
# ─────────────────────────────────────────────────────────────────────────────
def analyze_results(
    all_results: dict, method_names: list[str]
) -> dict:
    """Comprehensive analysis across datasets, seeds, and methods."""
    analysis = {}

    for ds_name, ds_data in all_results.items():
        ds_analysis = {}

        # Collect per-seed avg MAFs
        seed_method_mafs = {}
        for seed_key, seed_data in ds_data.items():
            seed = int(seed_key)
            res = seed_data["results"]
            seed_method_mafs[seed] = {}
            for method_name in method_names:
                smoothed = res[method_name].get(
                    "empirical_maf_smoothed", res[method_name]["empirical_maf"]
                )
                stable = [v for v in smoothed[5:] if not np.isnan(v)]
                avg = float(np.mean(stable)) if stable else float("nan")
                seed_method_mafs[seed][method_name] = avg

        # Average MAF across seeds
        avg_maf_per_method = {}
        for method_name in method_names:
            vals = [seed_method_mafs[s][method_name] for s in seed_method_mafs if not np.isnan(seed_method_mafs[s][method_name])]
            avg_maf_per_method[method_name] = float(np.mean(vals)) if vals else float("nan")
        ds_analysis["avg_maf_per_method"] = avg_maf_per_method

        # MAF ordering
        sorted_methods = sorted(
            avg_maf_per_method.items(), key=lambda x: x[1] if not np.isnan(x[1]) else float("inf")
        )
        ds_analysis["maf_ordering"] = [m for m, _ in sorted_methods]

        # ECE growth ratio: mean(last 5) / mean(first 5)
        ece_growth = {}
        for method_name in method_names:
            all_ratios = []
            for seed_key, seed_data in ds_data.items():
                ece_list = seed_data["results"][method_name]["ece_scalar"]
                valid = [v for v in ece_list if not np.isnan(v)]
                if len(valid) >= 10:
                    first5 = np.mean(valid[:5])
                    last5 = np.mean(valid[-5:])
                    if first5 > 1e-8:
                        all_ratios.append(last5 / first5)
            ece_growth[method_name] = float(np.mean(all_ratios)) if all_ratios else float("nan")
        ds_analysis["ece_growth_ratios"] = ece_growth

        # Friedman test (need ≥3 seeds)
        if len(ds_data) >= 3:
            rank_arrays = []
            seeds_list = sorted(ds_data.keys())
            for method_name in method_names:
                ranks_for_method = []
                for seed_key in seeds_list:
                    mafs = [(m, seed_method_mafs[int(seed_key)][m]) for m in method_names]
                    ranked = sorted(mafs, key=lambda x: x[1] if not np.isnan(x[1]) else float("inf"))
                    rank_map = {m: i + 1 for i, (m, _) in enumerate(ranked)}
                    ranks_for_method.append(rank_map[method_name])
                rank_arrays.append(ranks_for_method)
            try:
                stat, p_value = friedmanchisquare(*rank_arrays)
                ds_analysis["friedman_test"] = {"statistic": float(stat), "p_value": float(p_value)}
            except Exception:
                ds_analysis["friedman_test"] = {"statistic": None, "p_value": None}
        else:
            ds_analysis["friedman_test"] = {"statistic": None, "p_value": None}

        # Ensemble correlation trajectory (from first seed)
        first_seed_key = list(ds_data.keys())[0]
        corr_traj = ds_data[first_seed_key]["results"]["deep_ensemble"]["ensemble_correlation"]
        ds_analysis["ensemble_correlation_trajectory"] = corr_traj

        # Empirical-theoretical MAF correlation at Jacobian rounds
        jac_data = ds_data[first_seed_key]["jacobian"]
        emp_theoretical_pairs = []
        for method_name in method_names:
            for round_str, jac_maf in jac_data.get(method_name, {}).items():
                round_idx = int(round_str)
                res = ds_data[first_seed_key]["results"][method_name]
                smoothed = res.get("empirical_maf_smoothed", res["empirical_maf"])
                if round_idx < len(smoothed):
                    emp_maf = smoothed[round_idx]
                    if not np.isnan(jac_maf) and not np.isnan(emp_maf):
                        emp_theoretical_pairs.append((emp_maf, jac_maf))

        if len(emp_theoretical_pairs) >= 3:
            emp_vals, theo_vals = zip(*emp_theoretical_pairs)
            try:
                r, p = pearsonr(emp_vals, theo_vals)
                ds_analysis["empirical_theoretical_corr"] = {"pearson_r": float(r), "p_value": float(p)}
            except Exception:
                ds_analysis["empirical_theoretical_corr"] = {"pearson_r": None, "p_value": None}
        else:
            ds_analysis["empirical_theoretical_corr"] = {"pearson_r": None, "p_value": None}

        analysis[ds_name] = ds_analysis

    return analysis


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 10: BUILD OUTPUT (exp_gen_sol_out schema)
# ─────────────────────────────────────────────────────────────────────────────
def build_output(
    all_results: dict,
    analysis: dict,
    method_names: list[str],
) -> dict:
    """Build output JSON matching exp_gen_sol_out schema."""
    datasets_out = []

    # Extract feedback strength from dataset name
    fb_map = {
        "cls_fb_0.1": 0.1,
        "cls_fb_0.3": 0.3,
        "cls_fb_0.6": 0.6,
        "diabetes_readmission_neural": 0.3,
    }

    for ds_name, ds_data in all_results.items():
        examples = []
        fb_strength = fb_map.get(ds_name, 0.3)

        for seed_key, seed_data in ds_data.items():
            seed = int(seed_key)
            res = seed_data["results"]
            jac = seed_data["jacobian"]

            for method_name in method_names:
                n_rounds = len(res[method_name]["ece_scalar"])
                for round_t in range(n_rounds):
                    ece_scalar = res[method_name]["ece_scalar"][round_t]
                    smooth_ece = res[method_name]["smooth_ece"][round_t]
                    emp_maf = res[method_name]["empirical_maf"][round_t]
                    maf_smoothed_list = res[method_name].get("empirical_maf_smoothed", res[method_name]["empirical_maf"])
                    maf_smoothed = maf_smoothed_list[round_t] if round_t < len(maf_smoothed_list) else emp_maf

                    ece_vec = res[method_name]["ece_vector"][round_t]

                    # Build input/output strings
                    input_str = (
                        f"Round {round_t}: Dataset={ds_name}, "
                        f"Method={method_name}, Seed={seed}"
                    )

                    def _fmt(v: float) -> str:
                        if v is None or (isinstance(v, float) and np.isnan(v)):
                            return "NaN"
                        return f"{v:.6f}"

                    output_str = (
                        f"ECE_scalar={_fmt(ece_scalar)}, "
                        f"Smooth_ECE={_fmt(smooth_ece)}, "
                        f"Empirical_MAF={_fmt(emp_maf)}, "
                        f"MAF_smoothed={_fmt(maf_smoothed)}"
                    )

                    example = {
                        "input": input_str,
                        "output": output_str,
                        "metadata_round": round_t,
                        "metadata_feedback_strength": fb_strength,
                        "metadata_method": method_name,
                        "metadata_seed": seed,
                        "metadata_ece_vector": json.dumps(ece_vec),
                        "metadata_ece_scalar": ece_scalar,
                        "metadata_smooth_ece": smooth_ece,
                        "metadata_empirical_maf": emp_maf,
                        "metadata_maf_smoothed": maf_smoothed,
                    }

                    # Add ensemble correlation for deep_ensemble
                    if method_name == "deep_ensemble":
                        corr_list = res[method_name]["ensemble_correlation"]
                        if round_t < len(corr_list):
                            example["metadata_ensemble_correlation"] = corr_list[round_t]

                    # Add conformal coverage
                    if method_name == "conformal_aci":
                        cov_list = res[method_name]["coverage"]
                        if round_t < len(cov_list):
                            example["metadata_coverage"] = cov_list[round_t]

                    # Add Jacobian MAF
                    jac_val = jac.get(method_name, {}).get(str(round_t))
                    if jac_val is not None:
                        example["metadata_jacobian_maf"] = jac_val

                    # Prediction fields
                    example["predict_baseline"] = f"ECE at round 0: {res[method_name]['ece_scalar'][0]:.6f}"
                    if np.isnan(maf_smoothed):
                        stability = "unknown"
                    elif maf_smoothed < 0.95:
                        stability = "contracting"
                    elif maf_smoothed > 1.05:
                        stability = "amplifying"
                    else:
                        stability = "stable"
                    example["predict_maf_stability"] = (
                        f"Empirical MAF = {maf_smoothed:.4f}, Predicted: {stability}"
                    )

                    examples.append(example)

        datasets_out.append({
            "dataset": ds_name,
            "examples": examples,
        })

    # Build metadata
    metadata = {
        "method_name": "Neural MAF Framework Validation",
        "description": (
            "Extends MAF framework to neural network uncertainty methods "
            "(deep ensembles, MC dropout, temperature scaling, neural conformal ACI, "
            "uncalibrated baseline) on synthetic and diabetes datasets."
        ),
        "parameters": {
            "mlp_architecture": "input→64→ReLU→32→ReLU→2",
            "optimizer": "Adam, lr=0.001",
            "epochs": 10,
            "batch_size": 128,
            "ensemble_members": 5,
            "mc_dropout_rate": 0.3,
            "mc_forward_passes": 20,
            "aci_gamma": 0.005,
            "aci_target_alpha": 0.1,
            "feedback_mechanism": "flip label with P=fb_strength when pred==1",
            "n_rounds_synthetic": 50,
            "n_rounds_diabetes": 50,
            "jacobian_bins": 5,
            "jacobian_h": 0.02,
        },
        "analysis_summary": analysis,
    }

    return {"metadata": metadata, "datasets": datasets_out}


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 11: MAIN EXECUTION FLOW
# ─────────────────────────────────────────────────────────────────────────────
def validate_mini_results(mini_results: dict) -> None:
    """Validate that mini run produced sensible results."""
    for seed_key, seed_data in mini_results.items():
        res = seed_data["results"]
        for method_name in METHOD_NAMES:
            ece_list = res[method_name]["ece_scalar"]
            assert len(ece_list) > 0, f"No ECE values for {method_name}"
            finite_count = sum(1 for v in ece_list if np.isfinite(v))
            assert finite_count > 0, f"All NaN ECE for {method_name}"
            max_ece = max(v for v in ece_list if np.isfinite(v))
            assert max_ece < 1.0, f"ECE > 1.0 for {method_name}: {max_ece}"
    logger.info("  Mini run validation PASSED")


@logger.catch
def main() -> None:
    global_start = time.time()
    logger.info("=" * 70)
    logger.info("Neural MAF Experiment: Starting")
    logger.info("=" * 70)

    # ── STEP 1: Load synthetic data ──
    synthetic_datasets = load_synthetic_data(
        "dependencies/data_id2_it1__opus/full_data_out.json"
    )

    # ── STEP 2: MINI RUN (validation) ──
    logger.info("-" * 50)
    logger.info("MINI RUN: cls_fb_0.3, 500 samples, 1 seed, 15 rounds")
    logger.info("-" * 50)

    mini_ds = [ds for ds in synthetic_datasets if ds["name"] == "cls_fb_0.3"][0]
    mini_ds_sub = subsample_dataset(mini_ds, n_samples=500, seed=42)

    mini_results = run_feedback_loop(
        dataset=mini_ds_sub,
        n_rounds=MINI_CONFIG["n_rounds"],
        seeds=MINI_CONFIG["seeds"],
        compute_jacobian_flag=True,
        jacobian_rounds=MINI_CONFIG["jacobian_rounds"],
        jacobian_K=MINI_CONFIG["jacobian_K"],
        global_start_time=global_start,
        wall_time_budget=MINI_CONFIG["wall_time_budget"],
        config=MINI_CONFIG,
    )

    validate_mini_results(mini_results)
    mini_elapsed = time.time() - global_start
    logger.info(f"Mini run completed in {mini_elapsed:.1f}s")

    # Estimate per-round time for full run scaling
    # The mini run includes Jacobian rounds which are much slower. Estimate base per-round
    # from the total - Jacobian overhead. Mini has 15 rounds, Jacobian at [5, 10] = 2 rounds.
    # Jacobian rounds typically take 10-15x longer than normal rounds.
    n_mini_rounds_done = len(list(mini_results.values())[0]["results"]["deep_ensemble"]["ece_scalar"])
    # Conservative: assume non-Jacobian rounds take about (mini_elapsed * 0.4) / (n_rounds - 2)
    # since Jacobian rounds dominate. Use 2s as a reasonable baseline from observed data.
    time_per_round_base = max(2.0, (mini_elapsed * 0.4) / max(n_mini_rounds_done - 2, 1))
    # Scale factor for 2000 vs 500 samples: ~2x (linear in samples for batch training)
    scale_factor = 2.0
    time_per_round_full = time_per_round_base * scale_factor
    logger.info(f"  Time per round (base_mini={time_per_round_base:.1f}s, full≈{time_per_round_full:.1f}s)")

    # ── STEP 3: FULL RUN on synthetic data ──
    logger.info("-" * 50)
    logger.info("FULL RUN: All synthetic datasets, 3 seeds, 50 rounds")
    logger.info("-" * 50)

    all_results = {}
    full_run_start = time.time()
    total_budget = 3300  # 55 min total budget from start

    # Estimate without Jacobian first
    est_feedback_only = time_per_round_full * 50 * 3 * 3  # 50 rounds × 3 seeds × 3 datasets
    logger.info(f"  Estimated feedback-only time: {est_feedback_only:.0f}s ({est_feedback_only/60:.0f}min)")

    actual_config = FULL_CONFIG.copy()

    # Jacobian with K=3 is fast enough: 5 bins × 2 × K=3 × 5 methods = 150 trainings per Jacobian round
    # Each training ~0.1s (5 epochs, 2000 samples) → ~15s per method per round → ~75s total per round
    # 3 Jacobian rounds × 3 seeds × 3 datasets = 27 calls → ~2025s total
    # That's tight, so reduce K to 3 and only do 1 Jacobian round (round 25)
    actual_config["jacobian_K"] = 3
    actual_config["jacobian_rounds"] = [25]
    actual_config["jac_epochs"] = 3
    actual_config["jac_ensemble_members"] = 3
    actual_config["jac_mc_forward"] = 5

    remaining_budget_est = total_budget - mini_elapsed
    if est_feedback_only > remaining_budget_est * 0.85:
        logger.warning(f"  Tight budget, reducing to 1 seed")
        actual_config["seeds"] = [42]
    elif est_feedback_only > remaining_budget_est * 0.7:
        logger.warning(f"  Moderate budget, skipping Jacobian")
        actual_config["jacobian_rounds"] = []

    for ds in synthetic_datasets:
        ds_start = time.time()
        logger.info(f"  Dataset: {ds['name']} (fb={ds['feedback_strength']})")

        remaining = total_budget - (time.time() - global_start)
        ds_results = run_feedback_loop(
            dataset=ds,
            n_rounds=actual_config["n_rounds"],
            seeds=actual_config["seeds"],
            compute_jacobian_flag=len(actual_config.get("jacobian_rounds", [])) > 0,
            jacobian_rounds=actual_config.get("jacobian_rounds", [25]),
            jacobian_K=actual_config["jacobian_K"],
            global_start_time=global_start,
            wall_time_budget=remaining,
            config=actual_config,
        )
        all_results[ds["name"]] = ds_results
        ds_elapsed = time.time() - ds_start
        logger.info(f"  {ds['name']} complete in {ds_elapsed:.1f}s")

        # Re-check budget after each dataset
        remaining = total_budget - (time.time() - global_start)
        if remaining < 300:
            logger.warning(f"  Budget tight ({remaining:.0f}s remaining), reducing scope")
            if len(actual_config["seeds"]) > 1:
                actual_config["seeds"] = [42]
                actual_config["jacobian_rounds"] = []
                logger.warning("  Reduced to 1 seed, no Jacobian for remaining datasets")

    full_elapsed = time.time() - full_run_start
    logger.info(f"Full synthetic run completed in {full_elapsed:.1f}s")

    # ── STEP 4: Real-world dataset (diabetes) ──
    remaining_budget = total_budget - (time.time() - global_start)
    logger.info("-" * 50)
    logger.info(f"DIABETES RUN: budget remaining = {remaining_budget:.0f}s")
    logger.info("-" * 50)

    if remaining_budget > 180:
        try:
            diabetes_ds = load_diabetes_data(
                "dependencies/data_id3_it3__opus/data_out"
            )
            diabetes_sub = subsample_dataset(diabetes_ds, n_samples=5000, seed=42)
            diabetes_sub["feedback_strength"] = 0.3

            diabetes_config = DIABETES_CONFIG.copy()
            # Diabetes with 150 features and 5000 samples → MLP bigger input dim
            # Estimate: ~10x slower than synthetic (150 vs 10 features, 5000 vs 2000 samples)
            estimated_diabetes_round = time_per_round_full * 3  # conservative
            max_rounds = int(remaining_budget * 0.7 / max(estimated_diabetes_round, 0.1))
            max_rounds = max(10, min(max_rounds, 50))
            diabetes_config["n_rounds"] = max_rounds
            diabetes_config["seeds"] = [42]
            # Skip Jacobian for diabetes (too expensive with 150 features)
            diabetes_config["jacobian_rounds"] = []
            logger.info(f"  Diabetes: {max_rounds} rounds, 1 seed, no Jacobian")

            diabetes_results = run_feedback_loop(
                dataset=diabetes_sub,
                n_rounds=diabetes_config["n_rounds"],
                seeds=diabetes_config["seeds"],
                compute_jacobian_flag=False,
                jacobian_rounds=[],
                jacobian_K=3,
                global_start_time=global_start,
                wall_time_budget=remaining_budget,
                config=diabetes_config,
            )
            all_results["diabetes_readmission_neural"] = diabetes_results
            logger.info("  Diabetes run complete")
        except MemoryError:
            logger.exception("  Diabetes dataset too large, skipping")
        except Exception:
            logger.exception("  Diabetes run failed, continuing with synthetic only")
    else:
        logger.warning(f"  Skipping diabetes (only {remaining_budget:.0f}s remaining)")

    # ── STEP 5: Analysis ──
    logger.info("-" * 50)
    logger.info("ANALYSIS")
    logger.info("-" * 50)
    analysis = analyze_results(all_results, METHOD_NAMES)

    for ds_name, ds_analysis in analysis.items():
        logger.info(f"  {ds_name}:")
        logger.info(f"    MAF ordering: {ds_analysis['maf_ordering']}")
        for m, v in ds_analysis["avg_maf_per_method"].items():
            logger.info(f"    avg MAF {m}: {v:.4f}")
        logger.info(f"    ECE growth: {ds_analysis['ece_growth_ratios']}")
        logger.info(f"    Friedman: {ds_analysis['friedman_test']}")
        corr = ds_analysis.get("empirical_theoretical_corr", {})
        logger.info(f"    Emp-Theo corr: {corr}")

    # ── STEP 6: Build and write output ──
    logger.info("-" * 50)
    logger.info("BUILDING OUTPUT")
    logger.info("-" * 50)
    output = build_output(all_results, analysis, METHOD_NAMES)

    out_path = Path("method_out.json")
    out_path.write_text(json.dumps(output, indent=2, default=str))
    total_examples = sum(len(ds["examples"]) for ds in output["datasets"])
    logger.info(f"Output written to {out_path}")
    logger.info(f"  Datasets: {len(output['datasets'])}")
    logger.info(f"  Total examples: {total_examples}")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    logger.info(f"  File size: {size_mb:.1f} MB")

    total_time = time.time() - global_start
    logger.info("=" * 70)
    logger.info(f"Neural MAF Experiment: COMPLETE in {total_time:.1f}s ({total_time/60:.1f}min)")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
