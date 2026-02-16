# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "pandas>=2.0",
#     "numpy>=1.26,<2.3",
#     "scikit-learn>=1.3",
# ]
# ///
"""
data.py - Prepare clinical & financial risk prediction datasets for MAF framework validation.

Loads the 2 BEST datasets from temp/datasets/, applies cleaning, stratified 60/20/20 fold
splits, and outputs schema-compliant JSON grouped by dataset.

Selected Datasets (best 2 for MAF framework validation):
  1. diabetes_readmission (clinical) - UCI Diabetes 130-Hospitals, 101k rows, intervention feedback
  2. give_me_some_credit (financial) - Kaggle 2011 credit scoring, 150k rows, selection bias feedback

These two provide the cross-domain diversity (clinical + financial) required for MAF external
validation, with different feedback mechanisms (intervention_effect vs selection_bias).

Output: If full_data_out.json > 100MB, splits into data_out/ directory with numbered parts.
"""
import glob
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

# --- Resource limits (14GB RAM, 1hr CPU) ---
resource.setrlimit(resource.RLIMIT_AS, (14 * 1024**3, 14 * 1024**3))
resource.setrlimit(resource.RLIMIT_CPU, (3600, 3600))

# --- Paths ---
WS = Path(__file__).parent
TEMP = WS / "temp" / "datasets"
OUTPUT = WS / "full_data_out.json"
SPLIT_DIR = WS / "data_out"
MAX_FILE_SIZE_MB = 95  # Stay under 100MB per part
SEED = 42


def load_hf_json_dataset(
    train_paths: list[Path],
    test_path: Path,
    target_col: str,
) -> pd.DataFrame:
    """Load HuggingFace-downloaded JSON (train parts + test), combine into single DataFrame.

    Args:
        train_paths: One or more JSON files containing the training split.
        test_path: Single JSON file containing the test split.
        target_col: Name of the target column for distribution reporting.
    """
    train_data: list = []
    for tp in train_paths:
        with open(tp) as f:
            train_data.extend(json.load(f))
        print(f"  Loaded train part: {tp.name} ({len(train_data)} cumulative rows)")
    with open(test_path) as f:
        test_data = json.load(f)
    df_train = pd.DataFrame(train_data)
    df_test = pd.DataFrame(test_data)
    df = pd.concat([df_train, df_test], ignore_index=True)
    print(f"  Total: {len(df_train)} train + {len(df_test)} test = {len(df)} rows")
    print(f"  Target '{target_col}' distribution: {df[target_col].value_counts().to_dict()}")
    return df


def stratified_fold_split(
    y: np.ndarray,
    seed: int = SEED,
) -> np.ndarray:
    """Assign 60/20/20 stratified folds (0=train, 1=cal, 2=test)."""
    n = len(y)
    folds = np.zeros(n, dtype=int)

    # First split: 60% train vs 40% rest
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.4, random_state=seed)
    train_idx, rest_idx = next(sss1.split(np.zeros(n), y))
    folds[train_idx] = 0  # train

    # Second split: 50% of rest = 20% cal, 50% of rest = 20% test
    y_rest = y[rest_idx]
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    cal_local_idx, test_local_idx = next(sss2.split(np.zeros(len(y_rest)), y_rest))
    folds[rest_idx[cal_local_idx]] = 1  # calibration
    folds[rest_idx[test_local_idx]] = 2  # test

    # Verify distribution
    for fold_id, name in enumerate(["train", "cal", "test"]):
        count = (folds == fold_id).sum()
        pct = count / n * 100
        print(f"    Fold {fold_id} ({name}): {count} ({pct:.1f}%)")

    return folds


def build_examples(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    folds: np.ndarray,
    metadata_extras: dict,
) -> list[dict]:
    """Convert DataFrame rows to schema-compliant examples."""
    examples = []
    feature_names = list(feature_cols)

    for idx in range(len(df)):
        row = df.iloc[idx]
        # Build input as JSON string of feature values
        features = {}
        for col in feature_cols:
            val = row[col]
            if isinstance(val, (np.integer,)):
                val = int(val)
            elif isinstance(val, (np.floating,)):
                val = float(val)
            features[col] = val

        example = {
            "input": json.dumps(features),
            "output": str(int(row[target_col])),
            "metadata_fold": int(folds[idx]),
            "metadata_feature_names": feature_names,
            "metadata_task_type": "classification",
            "metadata_n_classes": 2,
            "metadata_row_index": idx,
        }
        # Add extra metadata
        for k, v in metadata_extras.items():
            example[f"metadata_{k}"] = v

        examples.append(example)

    return examples


def process_diabetes_readmission() -> dict:
    """Process UCI Diabetes 130-Hospitals Readmission dataset."""
    print("\n=== Dataset 1: Diabetes Readmission (Clinical) ===")
    train_paths = sorted(TEMP.glob("full_imodels_diabetes-readmission_train_part*.json"))
    if not train_paths:
        raise FileNotFoundError("No diabetes train part files found in temp/datasets/")
    test_path = TEMP / "full_imodels_diabetes-readmission_test.json"

    df = load_hf_json_dataset(
        train_paths=train_paths,
        test_path=test_path,
        target_col="readmitted",
    )

    target_col = "readmitted"
    feature_cols = [c for c in df.columns if c != target_col]
    print(f"  Features: {len(feature_cols)} columns")
    print(f"  Missing values: {df[feature_cols].isnull().sum().sum()}")

    # Stratified fold split
    print("  Fold assignment (60/20/20):")
    y = df[target_col].values.astype(int)
    folds = stratified_fold_split(y=y)

    # Build examples
    examples = build_examples(
        df=df,
        feature_cols=feature_cols,
        target_col=target_col,
        folds=folds,
        metadata_extras={
            "feedback_type": "intervention_effect",
            "domain": "clinical",
            "source_url": "https://huggingface.co/datasets/imodels/diabetes-readmission",
        },
    )

    return {
        "dataset": "diabetes_readmission",
        "examples": examples,
    }


def process_give_me_some_credit() -> dict:
    """Process Kaggle Give Me Some Credit dataset."""
    print("\n=== Dataset 2: Give Me Some Credit (Financial) ===")
    csv_path = TEMP / "give_me_some_credit_raw.csv"
    df = pd.read_csv(csv_path)
    print(f"  Raw shape: {df.shape}")

    # Drop unnamed index column (first column)
    if df.columns[0] == "" or "Unnamed" in str(df.columns[0]):
        df = df.drop(columns=[df.columns[0]])
        print(f"  Dropped index column, new shape: {df.shape}")

    target_col = "SeriousDlqin2yrs"
    feature_cols = [c for c in df.columns if c != target_col]

    print(f"  Target '{target_col}' distribution: {df[target_col].value_counts().to_dict()}")

    # Handle missing values
    print("  Missing values before imputation:")
    for col in feature_cols:
        n_missing = df[col].isnull().sum()
        if n_missing > 0:
            pct = n_missing / len(df) * 100
            print(f"    {col}: {n_missing} ({pct:.1f}%)")

    # Impute MonthlyIncome with median
    median_income = df["MonthlyIncome"].median()
    df["MonthlyIncome"] = df["MonthlyIncome"].fillna(median_income)
    print(f"  Imputed MonthlyIncome with median={median_income}")

    # Impute NumberOfDependents with 0
    df["NumberOfDependents"] = df["NumberOfDependents"].fillna(0)
    print("  Imputed NumberOfDependents with 0")

    # Cap extreme outliers in past-due columns (known data errors: 96, 98)
    pastdue_cols = [
        "NumberOfTime30-59DaysPastDueNotWorse",
        "NumberOfTimes90DaysLate",
        "NumberOfTime60-89DaysPastDueNotWorse",
    ]
    for col in pastdue_cols:
        n_extreme = (df[col] >= 96).sum()
        if n_extreme > 0:
            df[col] = df[col].clip(upper=20)
            print(f"  Clipped {col}: {n_extreme} extreme values capped to 20")

    print(f"  Features: {len(feature_cols)} columns")
    print(f"  Missing values after cleaning: {df[feature_cols].isnull().sum().sum()}")

    # Stratified fold split
    print("  Fold assignment (60/20/20):")
    y = df[target_col].values.astype(int)
    folds = stratified_fold_split(y=y)

    # Build examples
    examples = build_examples(
        df=df,
        feature_cols=feature_cols,
        target_col=target_col,
        folds=folds,
        metadata_extras={
            "feedback_type": "selection_bias",
            "domain": "financial",
            "source_url": "https://www.kaggle.com/c/GiveMeSomeCredit",
        },
    )

    return {
        "dataset": "give_me_some_credit",
        "examples": examples,
    }


def build_metadata(datasets: list[dict]) -> dict:
    """Build top-level metadata object."""
    metadata = {
        "description": "Real-world datasets for Miscalibration Amplification Factor (MAF) framework external validation",
        "feedback_strengths": [0.1, 0.3, 0.6],
        "fold_assignment": {
            "0": "train (60%)",
            "1": "calibration (20%)",
            "2": "test (20%)",
        },
        "random_seed": SEED,
        "datasets_info": {
            "diabetes_readmission": {
                "source": "imodels/diabetes-readmission (HuggingFace)",
                "original_source": "UCI Diabetes 130-US Hospitals 1999-2008",
                "n_samples": None,
                "n_features": None,
                "target": "readmitted",
                "feedback_mechanism": (
                    "Clinical intervention: readmission risk > threshold triggers discharge "
                    "planning (medication review, follow-up scheduling, patient education) "
                    "that reduces readmission probability"
                ),
                "license": "CC BY 4.0",
            },
            "give_me_some_credit": {
                "source": "Kaggle Give Me Some Credit (2011)",
                "original_source": "https://www.kaggle.com/c/GiveMeSomeCredit",
                "n_samples": None,
                "n_features": None,
                "target": "SeriousDlqin2yrs",
                "feedback_mechanism": (
                    "Selection bias: credit risk score determines loan approval. "
                    "Approved loans (score < threshold) have fully observed default outcomes. "
                    "Denied loans (score >= threshold) have censored observations"
                ),
                "license": "Kaggle competition data",
            },
        },
    }

    # Fill in sample/feature counts from actual data
    for ds in datasets:
        name = ds["dataset"]
        n_examples = len(ds["examples"])
        if n_examples > 0:
            first_input = json.loads(ds["examples"][0]["input"])
            n_features = len(first_input)
        else:
            n_features = 0
        metadata["datasets_info"][name]["n_samples"] = n_examples
        metadata["datasets_info"][name]["n_features"] = n_features

    return metadata


def split_dataset_to_parts(
    ds_entry: dict,
    metadata: dict,
    base_name: str,
    output_dir: Path,
    max_size_mb: float,
) -> list[Path]:
    """Split a single dataset entry into multiple JSON files, each under max_size_mb.

    Each part is a complete valid JSON file conforming to exp_sel_data_out schema,
    containing a subset of examples from this dataset.
    """
    examples = ds_entry["examples"]
    dataset_name = ds_entry["dataset"]

    # Estimate bytes per example by sampling
    sample_size = min(100, len(examples))
    sample_bytes = sum(len(json.dumps(examples[i])) for i in range(sample_size))
    avg_bytes_per_example = sample_bytes / sample_size
    metadata_bytes = len(json.dumps(metadata)) + 200  # overhead for structure

    max_bytes = int(max_size_mb * 1024 * 1024) - metadata_bytes
    examples_per_part = max(1, int(max_bytes / avg_bytes_per_example))

    print(f"  Avg bytes/example: {avg_bytes_per_example:.0f}")
    print(f"  Examples per part (~{max_size_mb}MB): {examples_per_part}")

    output_dir.mkdir(parents=True, exist_ok=True)
    part_files = []
    part_num = 1

    for start_idx in range(0, len(examples), examples_per_part):
        end_idx = min(start_idx + examples_per_part, len(examples))
        chunk = examples[start_idx:end_idx]

        part_data = {
            "metadata": metadata,
            "datasets": [{
                "dataset": dataset_name,
                "examples": chunk,
            }],
        }

        part_path = output_dir / f"{base_name}_{part_num}.json"
        with open(part_path, "w") as f:
            json.dump(part_data, f)

        size_mb = part_path.stat().st_size / (1024 * 1024)
        print(f"    Part {part_num}: {len(chunk):,} examples, {size_mb:.1f} MB -> {part_path.name}")
        part_files.append(part_path)
        part_num += 1

    return part_files


def generate_mini_preview(data: dict, output_dir: Path, base_name: str):
    """Generate mini (3 examples per dataset) and preview (truncated) versions."""
    max_items = 3
    max_str_len = 200

    def truncate_value(value):
        if isinstance(value, list):
            return [truncate_value(item) for item in value[:max_items]]
        elif isinstance(value, str):
            return value[:max_str_len] + "..." if len(value) > max_str_len else value
        elif isinstance(value, dict):
            return {k: truncate_value(v) for k, v in value.items()}
        return value

    # Mini: first 3 examples per dataset
    mini = {
        "metadata": data["metadata"],
        "datasets": [
            {"dataset": ds["dataset"], "examples": ds["examples"][:max_items]}
            for ds in data["datasets"]
        ],
    }
    mini_path = output_dir / f"mini_{base_name}.json"
    with open(mini_path, "w") as f:
        json.dump(mini, f, indent=2)
    print(f"  Mini: {mini_path.name} ({mini_path.stat().st_size / 1024:.1f} KB)")

    # Preview: truncated mini
    preview = truncate_value(mini)
    preview_path = output_dir / f"preview_{base_name}.json"
    with open(preview_path, "w") as f:
        json.dump(preview, f, indent=2)
    print(f"  Preview: {preview_path.name} ({preview_path.stat().st_size / 1024:.1f} KB)")


def main():
    start = time.time()
    print("=" * 60)
    print("DATA.PY - MAF Framework Validation Dataset Preparation")
    print("=" * 60)
    print("Selected: diabetes_readmission (clinical) + give_me_some_credit (financial)")

    # Process the 2 selected datasets
    datasets = []
    datasets.append(process_diabetes_readmission())
    datasets.append(process_give_me_some_credit())

    # Build metadata
    metadata = build_metadata(datasets)

    # Build full output
    output = {
        "metadata": metadata,
        "datasets": datasets,
    }

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    total = 0
    for ds in datasets:
        n = len(ds["examples"])
        total += n
        print(f"  {ds['dataset']}: {n:,} examples")
    print(f"  TOTAL: {total:,} examples")

    # Write full output first to check size
    print(f"\nWriting output to {OUTPUT}...")
    with open(OUTPUT, "w") as f:
        json.dump(output, f)
    file_size_mb = OUTPUT.stat().st_size / (1024 * 1024)
    print(f"Output file size: {file_size_mb:.1f} MB")

    if file_size_mb > 100:
        print(f"\nFile exceeds 100MB limit. Splitting into parts...")
        SPLIT_DIR.mkdir(parents=True, exist_ok=True)

        # Split using size-aware chunking: accumulate examples until we approach
        # the target size, then write a part and start a new one.
        # This handles mixed datasets with very different per-example sizes.
        metadata_json = json.dumps(metadata)
        overhead_bytes = len(metadata_json) + 500  # JSON structure overhead
        max_part_bytes = int(MAX_FILE_SIZE_MB * 1024 * 1024) - overhead_bytes

        # Build flat list: (dataset_name, example, approx_bytes)
        all_items = []
        for ds in datasets:
            for ex in ds["examples"]:
                ex_bytes = len(json.dumps(ex))
                all_items.append((ds["dataset"], ex, ex_bytes))

        print(f"  Total items to split: {len(all_items):,}")
        print(f"  Max part payload: {max_part_bytes / (1024*1024):.1f} MB")

        part_num = 1
        all_part_files = []
        current_chunk = []
        current_bytes = 0

        for ds_name, ex, ex_bytes in all_items:
            # If adding this example would exceed limit, flush current chunk
            if current_chunk and (current_bytes + ex_bytes) > max_part_bytes:
                # Write current chunk
                ds_groups: dict[str, list] = {}
                for cn, ce, _ in current_chunk:
                    ds_groups.setdefault(cn, []).append(ce)

                part_data = {
                    "metadata": metadata,
                    "datasets": [
                        {"dataset": dn, "examples": exs}
                        for dn, exs in ds_groups.items()
                    ],
                }
                part_path = SPLIT_DIR / f"full_data_out_{part_num}.json"
                with open(part_path, "w") as f:
                    json.dump(part_data, f)
                size_mb = part_path.stat().st_size / (1024 * 1024)
                ds_summary = ", ".join(
                    f"{dn}:{len(exs)}" for dn, exs in ds_groups.items()
                )
                print(f"    Part {part_num}: {len(current_chunk):,} examples ({ds_summary}), {size_mb:.1f} MB")
                all_part_files.append(part_path)
                part_num += 1
                current_chunk = []
                current_bytes = 0

            current_chunk.append((ds_name, ex, ex_bytes))
            current_bytes += ex_bytes

        # Flush remaining
        if current_chunk:
            ds_groups = {}
            for cn, ce, _ in current_chunk:
                ds_groups.setdefault(cn, []).append(ce)
            part_data = {
                "metadata": metadata,
                "datasets": [
                    {"dataset": dn, "examples": exs}
                    for dn, exs in ds_groups.items()
                ],
            }
            part_path = SPLIT_DIR / f"full_data_out_{part_num}.json"
            with open(part_path, "w") as f:
                json.dump(part_data, f)
            size_mb = part_path.stat().st_size / (1024 * 1024)
            ds_summary = ", ".join(
                f"{dn}:{len(exs)}" for dn, exs in ds_groups.items()
            )
            print(f"    Part {part_num}: {len(current_chunk):,} examples ({ds_summary}), {size_mb:.1f} MB")
            all_part_files.append(part_path)

        # Delete oversized original
        OUTPUT.unlink()
        print(f"\n  Deleted oversized {OUTPUT.name}")

        # Generate combined mini/preview at workspace root
        print("\nGenerating mini/preview versions...")
        generate_mini_preview(
            data=output,
            output_dir=WS,
            base_name="data_out",
        )

        print(f"\nTotal parts: {len(all_part_files)}")
        print(f"Split directory: {SPLIT_DIR}")
    else:
        # File fits in one piece - generate mini/preview at workspace root
        print("\nFile fits within 100MB limit. Generating mini/preview...")
        generate_mini_preview(data=output, output_dir=WS, base_name="data_out")

    elapsed = time.time() - start
    print(f"\nTotal runtime: {elapsed:.1f}s")
    print("DONE")


if __name__ == "__main__":
    main()
