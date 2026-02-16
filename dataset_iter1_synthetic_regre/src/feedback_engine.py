# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy>=1.26.0,<2.3.0",
# ]
# ///
"""
Feedback Engine for Iterative Self-Fulfilling Prophecy Simulation.

Implements a deterministic, asymmetric feedback mechanism for regression tasks:
- For samples where model prediction exceeds the median prediction,
  the target is shifted toward the prediction by a configurable strength factor.
- Samples with predictions at or below the median are left unchanged.

Usage as CLI:
    uv run feedback_engine.py --data round_t.json --predictions preds.json --strength 0.3 --output round_t1.json

Usage as module:
    from feedback_engine import apply_feedback
    updated_data = apply_feedback(round_t_data, model_predictions, feedback_strength=0.3)
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


def apply_feedback(
    round_t_data: list[dict[str, Any]],
    model_predictions: list[float],
    feedback_strength: float,
) -> list[dict[str, Any]]:
    """Apply self-fulfilling prophecy feedback to regression data.

    For samples where the model prediction exceeds the median prediction,
    the target is shifted: y_new = y_old + feedback_strength * (y_pred - y_old).
    All other samples are left unchanged.

    Args:
        round_t_data: List of dicts with keys {input, output, metadata_*}.
                      'output' must be a stringified float.
        model_predictions: List of floats, one prediction per sample (same order).
        feedback_strength: Float in [0.0, 1.0]. 0.0 = no feedback (identity).

    Returns:
        List of dicts with updated 'output' values. All metadata preserved.

    Raises:
        ValueError: If lengths mismatch or feedback_strength is out of range.
    """
    if len(round_t_data) != len(model_predictions):
        raise ValueError(
            f"Length mismatch: {len(round_t_data)} data samples vs "
            f"{len(model_predictions)} predictions"
        )

    if not (0.0 <= feedback_strength <= 1.0):
        raise ValueError(
            f"feedback_strength must be in [0.0, 1.0], got {feedback_strength}"
        )

    # Fast path: zero strength means no change
    if feedback_strength == 0.0:
        return [dict(sample) for sample in round_t_data]

    predictions = np.array(model_predictions, dtype=np.float64)
    median_pred = float(np.median(predictions))

    updated_data = []
    for sample, y_pred in zip(round_t_data, model_predictions):
        new_sample = dict(sample)  # shallow copy preserves all metadata
        y_old = float(sample["output"])

        if y_pred > median_pred:
            y_new = y_old + feedback_strength * (y_pred - y_old)
            new_sample["output"] = repr(y_new)
        # else: y_new = y_old (unchanged)

        updated_data.append(new_sample)

    return updated_data


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply self-fulfilling prophecy feedback to regression data."
    )
    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to JSON file with round-t data (list of dicts with input/output/metadata_*).",
    )
    parser.add_argument(
        "--predictions",
        type=str,
        required=True,
        help="Path to JSON file with model predictions (list of floats).",
    )
    parser.add_argument(
        "--strength",
        type=float,
        required=True,
        help="Feedback strength in [0.0, 1.0].",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Path to write the round-t+1 JSON output.",
    )
    args = parser.parse_args()

    data_path = Path(args.data)
    preds_path = Path(args.predictions)
    output_path = Path(args.output)

    if not data_path.exists():
        print(f"Error: data file not found: {data_path}", file=sys.stderr)
        sys.exit(1)
    if not preds_path.exists():
        print(f"Error: predictions file not found: {preds_path}", file=sys.stderr)
        sys.exit(1)

    round_t_data = json.loads(data_path.read_text(encoding="utf-8"))
    model_predictions = json.loads(preds_path.read_text(encoding="utf-8"))

    if not isinstance(round_t_data, list):
        print("Error: --data must contain a JSON array of sample dicts", file=sys.stderr)
        sys.exit(1)
    if not isinstance(model_predictions, list):
        print("Error: --predictions must contain a JSON array of floats", file=sys.stderr)
        sys.exit(1)

    updated = apply_feedback(
        round_t_data=round_t_data,
        model_predictions=model_predictions,
        feedback_strength=args.strength,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(updated, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Wrote {len(updated)} updated samples to {output_path}")


if __name__ == "__main__":
    main()
