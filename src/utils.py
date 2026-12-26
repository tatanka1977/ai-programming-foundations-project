from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

def load_config(config_path: str | Path = "configs/pipeline.yaml") -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path.resolve()}")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Pipeline config must parse to a dictionary.")
    return config


def load_datasets(
    config: dict[str, Any],
    repo_root: str | Path = ".",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = Path(repo_root).resolve()
    data_cfg = config["data"]
    train_path = root / data_cfg["train_path"]
    test_path = root / data_cfg["test_path"]

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df


def summarize_schema_and_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str = "Survived",
    id_col: str = "PassengerId",
) -> pd.DataFrame:
    train_cols = set(train_df.columns)
    test_cols = set(test_df.columns)

    train_unique_ids = int(train_df[id_col].nunique()) if id_col in train_df else -1
    test_unique_ids = int(test_df[id_col].nunique()) if id_col in test_df else -1
    train_target_missing = int(train_df[target_col].isna().sum()) if target_col in train_df else -1

    data = {
        "train": [
            int(train_df.shape[0]),
            int(train_df.shape[1]),
            ", ".join(sorted(train_cols - test_cols)) or "none",
            int(train_df.duplicated().sum()),
            train_unique_ids,
            train_target_missing,
        ],
        "test": [
            int(test_df.shape[0]),
            int(test_df.shape[1]),
            ", ".join(sorted(test_cols - train_cols)) or "none",
            int(test_df.duplicated().sum()),
            test_unique_ids,
            "n/a",
        ],
    }

    index = [
        "rows",
        "columns",
        "unique_columns_in_split",
        "duplicates",
        "unique_ids",
        "target_missing",
    ]
    return pd.DataFrame(data, index=index)

import numpy as np
import pandas as pd


def audit_data_quality(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    high_missing_threshold: float | None = None,
    clip_quantile: float | None = None,
) -> pd.DataFrame:
    cleaning_cfg = (config or {}).get("cleaning", {})

    if high_missing_threshold is None:
        high_missing_threshold = float(cleaning_cfg.get("high_missing_threshold", 0.5))

    if clip_quantile is None:
        clip_quantile = float(cleaning_cfg.get("clip_quantile", 0.99))

    rows = []

    for col in df.columns:
        series = df[col]
        non_null = series.dropna()
        missing_count = int(series.isna().sum())
        missing_pct = float(series.isna().mean())
        samples = non_null.unique()[:3]

        if pd.api.types.is_numeric_dtype(series) and len(non_null) > 0:
            cutoff = non_null.quantile(clip_quantile)
            pct_above_clip = round(float((non_null > cutoff).mean()) * 100, 2)
        else:
            pct_above_clip = np.nan

        rows.append(
            {
                "column": col,
                "dtype": str(series.dtype),
                "missing_count": missing_count,
                "missing_pct": round(missing_pct * 100, 2),
                "n_unique": int(non_null.nunique()),
                "exceeds_missing_threshold": missing_pct >= high_missing_threshold,
                "pct_above_clip_quantile": pct_above_clip,
                "sample_values": ", ".join(map(str, samples)),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values(by=["missing_pct", "column"], ascending=[False, True])
        .reset_index(drop=True)
    )

@dataclass(frozen=True)
class FittedPreprocessor:
    """Parameters learned exclusively from a training split or CV fold."""

    numeric_medians: dict[str, float]
    clip_upper_bounds: dict[str, float]
    one_hot_columns: list[str]
    encoded_feature_names: list[str]
    feature_columns: list[str]
    seed: int


def get_seed(config: dict[str, Any]) -> int:
    proj = config.get("project", {})
    return int(proj.get("seed", proj.get("random_seed", 28)))


def apply_structural_cleaning(
    df: pd.DataFrame,
    config: dict[str, Any],
    *,
    is_train: bool = False,
) -> pd.DataFrame:
    """Deduplicate train only, drop configured high-missing columns, and add missing flags."""
    out = df.copy()
    cleaning_cfg = config.get("cleaning", {})
    data_cfg = config.get("data", {})

    if is_train and cleaning_cfg.get("drop_duplicates", False):
        out = out.drop_duplicates().reset_index(drop=True)

    drop_cols = cleaning_cfg.get("drop_high_missing_cols", [])
    existing_drops = [c for c in drop_cols if c in out.columns]
    if existing_drops:
        out = out.drop(columns=existing_drops)

    suffix = cleaning_cfg.get("missing_flag_suffix", "_missing")
    num_cols = [c for c in data_cfg.get("num_cols", []) if c in out.columns]
    cat_cols = [
        c for c in data_cfg.get("categorical_cols", data_cfg.get("cat_cols", []))
        if c in out.columns
    ]

    for col in dict.fromkeys(num_cols + cat_cols):
        if out[col].isna().any():
            out[f"{col}{suffix}"] = out[col].isna().astype(int)

    return out


def fit_preprocessor(
    train_df: pd.DataFrame,
    config: dict[str, Any],
) -> FittedPreprocessor:
    """Fit medians, upper clip bounds, and one-hot schema strictly on training data."""
    cleaning_cfg = config.get("cleaning", {})
    data_cfg = config.get("data", {})
    feat_cfg = config.get("features", {})

    strategy = cleaning_cfg.get("numeric_imputation", "median")
    if strategy != "median":
        raise ValueError(f"Unsupported numeric_imputation strategy: {strategy}")

    clip_q = cleaning_cfg.get("clip_quantile")
    num_cols = [c for c in data_cfg.get("num_cols", []) if c in train_df.columns]
    ohe_cols = [c for c in feat_cfg.get("one_hot_cols", []) if c in train_df.columns]
    drop_first = bool(feat_cfg.get("drop_first", False))

    numeric_medians: dict[str, float] = {}
    clip_upper_bounds: dict[str, float] = {}

    for col in num_cols:
        series = pd.to_numeric(train_df[col], errors="coerce")
        median_val = float(series.median())
        numeric_medians[col] = median_val
        if clip_q is not None:
            filled = series.fillna(median_val)
            clip_upper_bounds[col] = float(filled.quantile(float(clip_q)))

    if ohe_cols:
        dummies = pd.get_dummies(
            train_df[ohe_cols].astype("string").fillna("MISSING"),
            prefix=ohe_cols,
            drop_first=drop_first,
            dtype=int,
        )
        encoded_feature_names = list(dummies.columns)
    else:
        encoded_feature_names = []

    transformed_sample = transform_features(
        train_df,
        config,
        FittedPreprocessor(
            numeric_medians=numeric_medians,
            clip_upper_bounds=clip_upper_bounds,
            one_hot_columns=ohe_cols,
            encoded_feature_names=encoded_feature_names,
            feature_columns=[],
            seed=get_seed(config),
        ),
    )

    return FittedPreprocessor(
        numeric_medians=numeric_medians,
        clip_upper_bounds=clip_upper_bounds,
        one_hot_columns=ohe_cols,
        encoded_feature_names=encoded_feature_names,
        feature_columns=list(transformed_sample.columns),
        seed=get_seed(config),
    )


def transform_features(
    df: pd.DataFrame,
    config: dict[str, Any],
    fitted: FittedPreprocessor,
) -> pd.DataFrame:
    """Apply structural cleaning plus train-fitted imputation, clipping, and encoding."""
    feat_cfg = config.get("features", {})
    drop_first = bool(feat_cfg.get("drop_first", False))

    out = apply_structural_cleaning(df, config, is_train=False)

    # 1. Impute numeric columns using train medians
    for col, med in fitted.numeric_medians.items():
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(med)

    # 2. Clip upper tail using train quantile bounds
    for col, upper in fitted.clip_upper_bounds.items():
        if col in out.columns:
            out[col] = np.minimum(pd.to_numeric(out[col], errors="coerce"), upper)

    # 3. One-hot encode configured columns (including Pclass and Embarked)
    if fitted.one_hot_columns:
        present_ohe = [c for c in fitted.one_hot_columns if c in out.columns]
        if present_ohe:
            dummies = pd.get_dummies(
                out[present_ohe].astype("string").fillna("MISSING"),
                prefix=present_ohe,
                drop_first=drop_first,
                dtype=int,
            )
            out = out.drop(columns=present_ohe)
            out = pd.concat([out, dummies], axis=1)

        for col_name in fitted.encoded_feature_names:
            if col_name not in out.columns:
                out[col_name] = 0

        extra_dummy_cols = [
            c
            for c in out.columns
            if any(c.startswith(f"{col}_") for col in fitted.one_hot_columns)
            and c not in fitted.encoded_feature_names
        ]
        if extra_dummy_cols:
            out = out.drop(columns=extra_dummy_cols)

    # 4. Align column order once feature_columns has been finalized
    if fitted.feature_columns:
        for col_name in fitted.feature_columns:
            if col_name not in out.columns:
                out[col_name] = 0
        out = out[fitted.feature_columns]

    return out


def prepare_test_dataset(
    test_df: pd.DataFrame,
    config: dict[str, Any],
    fitted: FittedPreprocessor,
) -> pd.DataFrame:
    """Transform test_df using train-fitted parameters without mutating row count."""
    target_col = config.get("data", {}).get("target_col")
    test_features = test_df.drop(columns=[target_col], errors="ignore")
    return transform_features(test_features, config, fitted)