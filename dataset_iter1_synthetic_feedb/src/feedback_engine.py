# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26.0,<2.3.0"]
# ///
"""
Feedback Engine - Simulates label-corruption feedback loops.

Takes round-t data + model predictions and produces round-t+1 data by applying
a stochastic feedback mechanism:

    For each sample where prediction == 1, with probability equal to
    feedback_strength, flip the true label (simulating a treatment that
    changes the outcome).

The engine preserves `metadata_original_label` (ground truth from round 0)
and increments `metadata_round` by 1 on every pass.

Usage:
    uv run feedback_engine.py \\
        --data full_data_out.json \\
        --predictions predictions.json \\
        --feedback-strength 0.3 \\
        --output round1_data.json \\
        --random-state 42

    # Keep test fold untouched:
    uv run feedback_engine.py \\
        --data full_data_out.json \\
        --predictions predictions.json \\
        --feedback-strength 0.3 \\
        --output round1_data.json \\
        --exclude-folds test
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np


def apply_feedback(
    *,
    data: list[dict],
    predictions: list[int],
    feedback_strength: float,
    random_state: int | None = None,
    exclude_folds: set[str] | None = None,
) -> list[dict]:
    """Apply feedback mechanism to produce round-t+1 data.

    For each sample where prediction == 1, with probability `feedback_strength`,
    flip the true label. Increments metadata_round. Preserves metadata_original_label.

    Args:
        data: List of example dicts with "input", "output", "metadata_*" keys.
        predictions: List of model predictions (0 or 1), same length as data.
        feedback_strength: Probability of flipping label when prediction is positive.
        random_state: Seed for reproducibility.
        exclude_folds: Set of fold names to skip (e.g., {"test"}).

    Returns:
        New list of example dicts with corrupted labels (deep-copied, originals untouched).

    Raises:
        ValueError: If predictions length doesn't match data length.
    """
    if len(predictions) != len(data):
        raise ValueError(
            f"Length mismatch: {len(predictions)} predictions vs {len(data)} examples"
        )

    if exclude_folds is None:
        exclude_folds = set()

    rng = np.random.RandomState(seed=random_state)
    new_data = copy.deepcopy(data)
    flipped_count = 0

    for i, (example, pred) in enumerate(zip(new_data, predictions)):
        # Increment round regardless of whether label is flipped
        example["metadata_round"] = example.get("metadata_round", 0) + 1

        # Skip excluded folds
        fold = example.get("metadata_fold", "")
        if fold in exclude_folds:
            continue

        # Only apply feedback when model predicts positive (1)
        if int(pred) == 1:
            if rng.random() < feedback_strength:
                current_label = example["output"]
                # Flip: "0" -> "1", "1" -> "0"
                example["output"] = "1" if current_label == "0" else "0"
                flipped_count += 1

    return new_data, flipped_count


def load_data(data_path: str) -> dict:
    """Load JSON data from file path.

    Supports both the full schema ({"datasets": [...]}) and a flat list of examples.

    Args:
        data_path: Path to JSON file.

    Returns:
        Parsed JSON data.
    """
    with open(data_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_predictions(pred_path: str) -> list[int]:
    """Load predictions from JSON file (simple list of 0/1 integers).

    Args:
        pred_path: Path to JSON file containing a list of integers.

    Returns:
        List of integer predictions.
    """
    with open(pred_path, "r", encoding="utf-8") as f:
        preds = json.load(f)
    if not isinstance(preds, list):
        raise ValueError(f"Predictions file must contain a JSON array, got {type(preds).__name__}")
    return [int(p) for p in preds]


def main() -> None:
    """CLI entry point for feedback engine."""
    parser = argparse.ArgumentParser(
        description="Feedback Engine: simulate label-corruption feedback loops",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  uv run feedback_engine.py --data full_data_out.json --predictions preds.json --feedback-strength 0.3 --output round1.json
  uv run feedback_engine.py --data full_data_out.json --predictions preds.json --feedback-strength 0.3 --output round1.json --exclude-folds test
  uv run feedback_engine.py --data full_data_out.json --predictions preds.json --feedback-strength 0.6 --output round1.json --random-state 123
        """,
    )
    parser.add_argument(
        "--data", required=True, help="Path to input JSON data file (exp_sel_data_out schema)"
    )
    parser.add_argument(
        "--predictions", required=True, help="Path to predictions JSON file (list of 0/1 ints)"
    )
    parser.add_argument(
        "--feedback-strength",
        type=float,
        required=True,
        help="Probability of flipping label when prediction is positive (0.0 to 1.0)",
    )
    parser.add_argument(
        "--output", required=True, help="Path to write output JSON file"
    )
    parser.add_argument(
        "--random-state", type=int, default=None, help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--exclude-folds",
        nargs="*",
        default=[],
        help="Fold names to exclude from feedback (e.g., 'test')",
    )
    args = parser.parse_args()

    # Load data
    data = load_data(args.data)
    predictions = load_predictions(args.predictions)

    exclude_folds = set(args.exclude_folds) if args.exclude_folds else set()

    # Determine structure: multi-dataset or flat
    if isinstance(data, dict) and "datasets" in data:
        # Multi-dataset structure: apply feedback to each dataset's examples
        # Predictions must cover ALL examples across ALL datasets sequentially
        all_examples = []
        dataset_lengths = []
        for ds in data["datasets"]:
            all_examples.extend(ds["examples"])
            dataset_lengths.append(len(ds["examples"]))

        if len(predictions) != len(all_examples):
            print(
                f"Error: {len(predictions)} predictions but {len(all_examples)} total examples "
                f"across {len(data['datasets'])} datasets",
                file=sys.stderr,
            )
            sys.exit(1)

        new_examples, flipped_count = apply_feedback(
            data=all_examples,
            predictions=predictions,
            feedback_strength=args.feedback_strength,
            random_state=args.random_state,
            exclude_folds=exclude_folds,
        )

        # Re-partition back into datasets
        output_data = copy.deepcopy(data)
        idx = 0
        for ds in output_data["datasets"]:
            n = len(ds["examples"])
            ds["examples"] = new_examples[idx:idx + n]
            idx += n

    elif isinstance(data, list):
        # Flat list of examples
        if len(predictions) != len(data):
            print(
                f"Error: {len(predictions)} predictions but {len(data)} examples",
                file=sys.stderr,
            )
            sys.exit(1)

        output_data, flipped_count = apply_feedback(
            data=data,
            predictions=predictions,
            feedback_strength=args.feedback_strength,
            random_state=args.random_state,
            exclude_folds=exclude_folds,
        )
    else:
        print("Error: Unsupported JSON structure (expected object with 'datasets' or array)", file=sys.stderr)
        sys.exit(1)

    # Write output
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    total = len(predictions)
    print(f"Feedback applied: {flipped_count}/{total} labels flipped "
          f"(strength={args.feedback_strength}, seed={args.random_state})")
    print(f"Excluded folds: {exclude_folds or 'none'}")
    print(f"Output written to: {out_path}")


if __name__ == "__main__":
    main()
