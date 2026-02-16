# /// script
# requires-python = ">=3.10"
# dependencies = ["scikit-learn>=1.3.0", "numpy>=1.26.0,<2.3.0"]
# ///
"""
Synthetic Feedback Loop Classification Dataset Generator.

Generates 3 binary classification datasets at feedback strengths 0.1, 0.3, 0.6
using sklearn.datasets.make_classification. Each dataset has 2000 samples with
10 informative features, split 60/20/20 into train/cal/test folds.

Outputs full_data_out.json conforming to the exp_sel_data_out schema.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split


def generate_dataset(
    *,
    n_samples: int,
    feedback_strength: float,
    config_id: str,
    random_state: int = 42,
) -> list[dict]:
    """Generate a single synthetic binary classification dataset.

    Args:
        n_samples: Number of samples to generate.
        feedback_strength: Feedback strength label for metadata.
        config_id: Configuration identifier string.
        random_state: Random seed for reproducibility.

    Returns:
        List of example dicts matching the exp_sel_data_out schema.
    """
    X, y = make_classification(
        n_samples=n_samples,
        n_features=10,
        n_informative=10,
        n_redundant=0,
        n_repeated=0,
        n_classes=2,
        n_clusters_per_class=2,
        class_sep=1.0,
        flip_y=0.05,
        random_state=random_state,
    )

    # Split 60/20/20: first 60% train, then 50/50 on remaining 40% -> 20% cal, 20% test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=random_state, stratify=y
    )
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=random_state, stratify=y_temp
    )

    feature_names = json.dumps([f"x{i}" for i in range(10)])
    examples = []

    # Helper to build example dicts for each fold
    def _add_examples(X_fold: np.ndarray, y_fold: np.ndarray, fold_name: str) -> None:
        for xi, yi in zip(X_fold, y_fold):
            examples.append({
                "input": json.dumps(xi.tolist()),
                "output": str(int(yi)),
                "metadata_fold": fold_name,
                "metadata_feedback_strength": feedback_strength,
                "metadata_task_type": "classification",
                "metadata_config_id": config_id,
                "metadata_feature_names": feature_names,
                "metadata_round": 0,
                "metadata_original_label": str(int(yi)),
            })

    _add_examples(X_train, y_train, "train")
    _add_examples(X_cal, y_cal, "cal")
    _add_examples(X_test, y_test, "test")

    return examples


def main() -> None:
    """Generate all 3 datasets and write full_data_out.json."""
    feedback_strengths = [0.1, 0.3, 0.6]
    datasets = []

    for fs in feedback_strengths:
        config_id = f"cls_fb_{fs}"
        examples = generate_dataset(
            n_samples=2000,
            feedback_strength=fs,
            config_id=config_id,
            random_state=42,
        )
        datasets.append({
            "dataset": config_id,
            "examples": examples,
        })
        print(f"  Generated {config_id}: {len(examples)} examples")

        # Print fold distribution
        fold_counts = {}
        for ex in examples:
            fold = ex["metadata_fold"]
            fold_counts[fold] = fold_counts.get(fold, 0) + 1
        print(f"    Folds: {fold_counts}")

    output = {
        "metadata": {
            "description": "Synthetic binary classification datasets with feedback loop mechanisms",
            "generation_method": "sklearn.datasets.make_classification",
            "n_samples_per_dataset": 2000,
            "n_features": 10,
            "n_informative": 10,
            "n_redundant": 0,
            "class_sep": 1.0,
            "flip_y": 0.05,
            "random_state": 42,
            "feedback_strengths": [0.1, 0.3, 0.6],
            "fold_split": "60/20/20 train/cal/test",
            "feedback_mechanism": "label-flipping intervention on positive predictions",
        },
        "datasets": datasets,
    }

    out_path = Path(__file__).parent / "full_data_out.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    total = sum(len(ds["examples"]) for ds in datasets)
    print(f"\nWrote {out_path} ({total} total examples across {len(datasets)} datasets)")


if __name__ == "__main__":
    main()
