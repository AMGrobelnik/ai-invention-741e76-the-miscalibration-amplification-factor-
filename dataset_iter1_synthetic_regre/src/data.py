# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "scikit-learn>=1.3.0",
#     "numpy>=1.26.0,<2.3.0",
# ]
# ///
"""
Synthetic Regression Feedback Loop Dataset Generator.

Generates 3 synthetic regression datasets (2000 samples each) with different
feedback strength parameters (0.1, 0.3, 0.6) for studying self-fulfilling
prophecy effects in conformal prediction under distribution shift.

All 3 datasets share the same base data (random_state=42). The difference is
only in the metadata_feedback_strength, which tells the experiment executor
what feedback intensity to use when running the iterative feedback loop.

Output:
  - full_data_out.json  (6000 examples total: 3 configs × 2000 samples)
"""

import json
from pathlib import Path

import numpy as np
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
WORKSPACE = Path(__file__).resolve().parent
N_SAMPLES = 2000
N_FEATURES = 10
N_INFORMATIVE = 8
NOISE = 10.0
RANDOM_STATE = 42
FEEDBACK_STRENGTHS = [0.1, 0.3, 0.6]
FEATURE_NAMES = [f"x{i}" for i in range(N_FEATURES)]


def generate_base_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate base regression data with sklearn.

    Returns:
        (X, y, coef) where X is (N_SAMPLES, N_FEATURES), y is (N_SAMPLES,),
        and coef is (N_FEATURES,) true coefficients.
    """
    X, y, coef = make_regression(
        n_samples=N_SAMPLES,
        n_features=N_FEATURES,
        n_informative=N_INFORMATIVE,
        noise=NOISE,
        random_state=RANDOM_STATE,
        coef=True,
    )
    return X, y, coef


def split_into_folds(
    X: np.ndarray,
    y: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Split data 60/20/20 into train/cal/test folds.

    Returns:
        Dict mapping fold name -> (X_fold, y_fold, original_indices).
    """
    indices = np.arange(len(X))

    # First split: 60% train, 40% remainder
    X_train, X_rem, y_train, y_rem, idx_train, idx_rem = train_test_split(
        X, y, indices,
        test_size=0.4,
        random_state=RANDOM_STATE,
    )

    # Second split of remainder: 50/50 -> 20% cal, 20% test
    X_cal, X_test, y_cal, y_test, idx_cal, idx_test = train_test_split(
        X_rem, y_rem, idx_rem,
        test_size=0.5,
        random_state=RANDOM_STATE,
    )

    return {
        "train": (X_train, y_train, idx_train),
        "cal": (X_cal, y_cal, idx_cal),
        "test": (X_test, y_test, idx_test),
    }


def build_examples(
    folds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    feedback_strength: float,
    config_id: str,
) -> list[dict]:
    """Build schema-compliant example dicts for one config.

    Args:
        folds: Dict from split_into_folds().
        feedback_strength: The feedback strength parameter for this config.
        config_id: e.g. "reg_fb_0.1".

    Returns:
        List of example dicts with stringified input/output and metadata_* fields.
    """
    examples = []
    for fold_name, (X_fold, y_fold, idx_fold) in folds.items():
        for i in range(len(X_fold)):
            feature_list = X_fold[i].tolist()
            target_value = float(y_fold[i])
            row_index = int(idx_fold[i])

            example = {
                "input": json.dumps(feature_list),
                "output": repr(target_value),
                "metadata_fold": fold_name,
                "metadata_feedback_strength": feedback_strength,
                "metadata_task_type": "regression",
                "metadata_config_id": config_id,
                "metadata_feature_names": FEATURE_NAMES,
                "metadata_row_index": row_index,
            }
            examples.append(example)

    # Sort by row_index for deterministic ordering
    examples.sort(key=lambda ex: ex["metadata_row_index"])
    return examples


def build_full_dataset() -> dict:
    """Build the complete dataset structure with all 3 configs."""
    X, y, _coef = generate_base_data()
    folds = split_into_folds(X, y)

    datasets = []
    for strength in FEEDBACK_STRENGTHS:
        config_id = f"reg_fb_{strength}"
        examples = build_examples(
            folds=folds,
            feedback_strength=strength,
            config_id=config_id,
        )
        datasets.append({
            "dataset": config_id,
            "examples": examples,
        })

    return {
        "metadata": {
            "description": (
                "Synthetic regression datasets with feedback loop mechanisms "
                "at 3 strength levels for studying self-fulfilling prophecy "
                "effects in conformal prediction under distribution shift."
            ),
            "generation_method": "sklearn.datasets.make_regression",
            "n_samples_per_config": N_SAMPLES,
            "n_features": N_FEATURES,
            "n_informative": N_INFORMATIVE,
            "noise": NOISE,
            "random_state": RANDOM_STATE,
            "feedback_strengths": FEEDBACK_STRENGTHS,
            "feedback_mechanism": (
                "self-fulfilling prophecy: y_new = y_old + strength * (y_pred - y_old) "
                "for above-median predictions"
            ),
            "fold_split": "60/20/20 train/cal/test",
            "feature_names": FEATURE_NAMES,
        },
        "datasets": datasets,
    }


def write_json(data: dict, path: Path) -> None:
    """Write dict to JSON file with consistent formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"  Wrote {path.name}: {size_mb:.2f} MB")


def print_stats(data: dict, label: str) -> None:
    """Print summary statistics for a dataset."""
    print(f"\n--- {label} ---")
    for ds in data["datasets"]:
        name = ds["dataset"]
        examples = ds["examples"]
        n_total = len(examples)

        fold_counts: dict[str, int] = {}
        for ex in examples:
            fold = ex["metadata_fold"]
            fold_counts[fold] = fold_counts.get(fold, 0) + 1

        fold_str = ", ".join(f"{k}: {v}" for k, v in sorted(fold_counts.items()))
        print(f"  {name}: {n_total} samples ({fold_str})")

    total = sum(len(ds["examples"]) for ds in data["datasets"])
    print(f"  TOTAL: {total} samples")


def main() -> None:
    print("=" * 60)
    print("Synthetic Regression Feedback Loop Dataset Generator")
    print("=" * 60)

    # Generate full dataset
    print("\nGenerating base data...")
    full_data = build_full_dataset()
    print_stats(full_data, "Full Dataset")

    # Write full_data_out.json
    print("\nWriting JSON file...")
    write_json(full_data, WORKSPACE / "full_data_out.json")

    # Verification
    print("\n--- Verification ---")
    sample = full_data["datasets"][0]["examples"][0]
    features = json.loads(sample["input"])
    target = float(sample["output"])
    print(f"  Sample input parseable: {len(features)} features")
    print(f"  Sample output parseable: {target:.6f}")
    print(f"  Sample fold: {sample['metadata_fold']}")
    print(f"  Sample config_id: {sample['metadata_config_id']}")
    print(f"  Sample feedback_strength: {sample['metadata_feedback_strength']}")

    print("\nDone! Use aii_json format script to generate mini/preview versions.")


if __name__ == "__main__":
    main()
