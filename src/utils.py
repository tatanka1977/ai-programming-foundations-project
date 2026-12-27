from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import re
import numpy as np
import pandas as pd
import yaml

def load_config(config_path: str | Path = "configs/pipeline.yaml") -> dict[str, Any]:
    path = Path(config_path)
    """Load and validate a YAML pipeline configuration file.
        Parameters
        config_path : str or Path, default "configs/pipeline.yaml"
            Path to the YAML configuration file.
        Returns
        dict[str, Any]
            Parsed configuration dictionary.
        Raises
        FileNotFoundError
            If ``config_path`` does not exist.
        ValueError
            If the parsed YAML content is not a dictionary.
    """
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path.resolve()}")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Pipeline config must parse to a dictionary.")
    return config


def load_datasets(config: dict[str, Any],repo_root: str | Path = ".",) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load training and test CSV datasets using paths from the pipeline config.

        Parameters
        ----------
        config : dict[str, Any]
            Pipeline configuration containing a ``data`` mapping with
            ``train_path`` and ``test_path`` entries.
        repo_root : str or Path, default "."
            Base directory used to resolve relative dataset paths.

        Returns
        -------
        tuple[pd.DataFrame, pd.DataFrame]
            Loaded ``(train_df, test_df)`` DataFrames.
    """
    root = Path(repo_root).resolve()
    data_cfg = config["data"]
    train_path = root / data_cfg["train_path"]
    test_path = root / data_cfg["test_path"]

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df


def summarize_schema_and_split(train_df: pd.DataFrame,test_df: pd.DataFrame,target_col: str = "Survived",id_col: str = "PassengerId",) -> pd.DataFrame:
    """Summarize row/column counts, column differences, duplicates, and IDs across splits.

        Parameters
        ----------
        train_df : pd.DataFrame
            Training dataset split.
        test_df : pd.DataFrame
            Test dataset split.
        target_col : str, default "Survived"
            Target column checked for missing values in ``train_df``.
        id_col : str, default "PassengerId"
            Identifier column used to count unique IDs in each split.

        Returns
        -------
        pd.DataFrame
            Summary table indexed by ``rows``, ``columns``,
            ``unique_columns_in_split``, ``duplicates``, ``unique_ids``, and
            ``target_missing``, with ``train`` and ``test`` columns.
    """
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

def audit_data_quality(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
    high_missing_threshold: float | None = None,
    clip_quantile: float | None = None,
) -> pd.DataFrame:
    """Audit column types, missingness, cardinality, and upper-tail shares.

        Computes missing counts and percentages, unique non-null counts, sample
        values, threshold flags for missingness, and the share of non-null numeric
        values exceeding ``clip_quantile``. Results are sorted descending by
        ``missing_pct`` and ascending by ``column``.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame to audit.
        config : dict[str, Any] or None, default None
            Optional pipeline config supplying ``cleaning.high_missing_threshold``
            and ``cleaning.clip_quantile`` defaults.
        high_missing_threshold : float or None, default None
            Proportion threshold (0 to 1) for flagging high missingness. Falls
            back to config or ``0.5``.
        clip_quantile : float or None, default None
            Quantile (0 to 1) used to compute ``pct_above_clip_quantile`` for
            numeric columns. Falls back to config or ``0.99``.

        Returns
        -------
        pd.DataFrame
            Per-column quality audit table.
    """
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

import re
import pandas as pd


def parse_passenger_names(df: pd.DataFrame) -> pd.DataFrame:
    """Parse structured name fields, including ``title`` and ``family_name``, from ``Name``.

    Handles both standard ``"Last, Title. Given Names"`` records and archival
    parenthetical entries such as:
    - Married women: ``"Last, Mrs. Husband Given (First Middle Maiden)"``
    - Titled/unmarried women with brackets: ``"Last, Lady. (First Middle Maiden)"``
      or ``"Last, Miss. (First Maiden)"``

    Adds six columns to a copy of ``df``:
    - ``last_name``: Family name before the comma.
    - ``title``: Honorific between the comma and period (e.g., ``Mr``, ``Mrs``,
      ``Miss``, ``Lady``).
    - ``first_name``: Given name(s) (and middle name(s) if present). When a
      parenthetical name is present for ``Mrs``, ``Lady``, ``Miss``, ``Ms``,
      ``Mme``, or ``Mlle``, extracted from inside ``(...)`` excluding the final
      surname token (when at least two tokens exist).
    - ``maiden_name``: Trailing token inside ``(...)`` when extracted from a
      parenthetical name with 2+ tokens; ``pd.NA`` otherwise.
    - ``husband_name``: ``"<outside> <last_name>"`` when ``title == "Mrs"`` and
      text exists outside ``(...)``; ``pd.NA`` otherwise.
    - ``family_name``: ``last_name`` for males; ``husband_name`` for females when
      available, falling back to ``last_name``.

    Parameters
    ----------
    df : pd.DataFrame
        Input Titanic DataFrame containing ``Name`` (and optionally ``Sex``).

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with parsed name columns appended.
    """
    out = df.copy()
    has_sex = "Sex" in out.columns
    bracket_titles = {"Mrs", "Lady", "Miss", "Ms", "Mme", "Mlle"}

    def _extract_fields(row: pd.Series) -> dict[str, object]:
        raw_name = row["Name"]
        sex = str(row["Sex"]).strip().lower() if has_sex and pd.notna(row["Sex"]) else None

        empty = {
            "last_name": pd.NA,
            "title": pd.NA,
            "first_name": pd.NA,
            "maiden_name": pd.NA,
            "husband_name": pd.NA,
            "family_name": pd.NA,
        }
        if pd.isna(raw_name):
            return empty

        name_str = str(raw_name).strip()
        m = re.match(r"^([^,]+),\s*([^.]+)\.\s*(.*)$", name_str)
        if not m:
            return {**empty, "first_name": name_str or pd.NA}

        last_name = m.group(1).strip() or pd.NA
        title = m.group(2).strip() or pd.NA
        rest = m.group(3).strip()

        paren = re.search(r"\(([^)]+)\)", rest)
        outside = re.sub(r"\([^)]*\)", "", rest).strip() if paren else rest
        inside_tokens = paren.group(1).strip().split() if paren else []

        husband_name = pd.NA
        maiden_name = pd.NA

        if paren and title in bracket_titles and inside_tokens:
            # For Mrs with a husband name outside brackets, preserve husband_name
            if title == "Mrs" and outside and last_name is not pd.NA:
                husband_name = f"{outside} {last_name}".strip()

            # Take given/middle names from brackets; last token as maiden_name when 2+ tokens
            if len(inside_tokens) >= 2:
                first_name = " ".join(inside_tokens[:-1])
                maiden_name = inside_tokens[-1]
            else:
                first_name = inside_tokens[0]
        else:
            first_name = outside or pd.NA

        is_female = sex == "female" if sex is not None else title in bracket_titles
        if is_female and pd.notna(husband_name):
            family_name = husband_name
        else:
            family_name = last_name

        return {
            "last_name": last_name,
            "title": title,
            "first_name": first_name,
            "maiden_name": maiden_name,
            "husband_name": husband_name,
            "family_name": family_name,
        }

    parsed = out.apply(_extract_fields, axis=1).apply(pd.Series)
    return pd.concat([out, parsed], axis=1)

