from __future__ import annotations
from pathlib import Path
from typing import Any
import re
import numpy as np
import pandas as pd
import yaml

def audit_data_quality(df: pd.DataFrame,config: dict[str, Any] | None = None,high_missing_threshold: float | None = None,clip_quantile: float | None = None,) -> pd.DataFrame:
    """ Audit column types, missingness, cardinality, and upper-tail shares.

        Computes missing counts and percentages, unique non-null counts, sample
        values, threshold flags for missingness, and the share of non-null numeric
        values exceeding ``clip_quantile``. Results are sorted descending by
        ``missing_pct`` and ascending by ``column``.

        Parameters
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

# loading functions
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

# cleaning functions
def clean_cabin_and_embarked(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize cabin deck labels and fill missing embarkation ports.

    Parameters
    ----------
    df : pd.DataFrame
        Input passenger table containing optional ``Cabin`` and ``Embarked`` columns.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with a standardized ``Deck`` column and cleaned ``Embarked`` values.
    """
    cleaned = df.copy()

    if "Cabin" in cleaned.columns:
        cleaned["Deck"] = (
            cleaned["Cabin"]
            .astype("string")
            .str.strip()
            .str[0]
            .str.upper()
            .fillna("Unknown")
        )

    if "Embarked" in cleaned.columns:
        cleaned["Embarked"] = (
            cleaned["Embarked"]
            .astype("string")
            .str.strip()
            .str.upper()
            .replace({"": pd.NA, "NAN": pd.NA})
            .fillna("Unknown")
        )

    return cleaned
def process_name(name: object,templates: dict[str, str],) -> dict[str, str | None]:
    """Parse a passenger name using structural template strings instead of hardcoded titles.

    Example templates
    -----------------
    - ``"standard"``: ``"family_name, title first_name second_name"``
    - ``"paren"``:    ``"family_name, title _ _ (first_name second_name maiden_name)"``

    Tokens marked ``_`` in a template are intentionally ignored (e.g. husband's
    given names before parentheses for married women).
    """
    result: dict[str, str | None] = {
        "family_name": None,
        "title": None,
        "first_name": None,
        "second_name": None,
        "maiden_name": None,
    }

    if name is None or pd.isna(name):
        return result

    text = str(name).strip()
    if not text:
        return result

    # 1. Family name before the first comma
    if "," in text:
        family_part, rest = text.split(",", 1)
        result["family_name"] = family_part.strip() or None
        rest = rest.strip()
    else:
        rest = text

    # 2. Split out optional parenthetical block
    paren_match = re.search(r"\(([^)]+)\)", rest)
    paren_tokens = (
        [t.strip('"“”\'') for t in paren_match.group(1).split() if t.strip('"“”\'')]
        if paren_match
        else []
    )
    outside_paren = re.sub(r"\([^)]*\)", "", rest).strip()

    # 3. Extract title dynamically (leading token ending with '.')
    title_match = re.match(r"^([A-Za-z][A-Za-z0-9-]*\.)\s*(.*)$", outside_paren)
    if title_match:
        result["title"] = title_match.group(1)
        outside_tokens = [
            t.strip('"“”\'') for t in title_match.group(2).split() if t.strip('"“”\'')
        ]
    else:
        outside_tokens = [
            t.strip('"“”\'') for t in outside_paren.split() if t.strip('"“”\'')
        ]

    # 4. Choose template: parenthetical if (...) is present, otherwise standard
    chosen = templates["paren"] if paren_tokens else templates["standard"]

    # Extract field names declared inside (...) of the template (if any)
    t_paren_match = re.search(r"\(([^)]+)\)", chosen)
    paren_fields = t_paren_match.group(1).split() if t_paren_match else []

    # Extract field names declared after "title" and outside (...)
    t_after_comma = chosen.split(",", 1)[1] if "," in chosen else chosen
    t_outside = re.sub(r"\([^)]*\)", "", t_after_comma).strip()
    outside_fields = t_outside.split()
    if outside_fields and outside_fields[0] == "title":
        outside_fields = outside_fields[1:]

    # 5. Map outside tokens (skipping `_` placeholders)
    for field, token in zip(outside_fields, outside_tokens):
        if field != "_":
            result[field] = token

    # 6. Map parenthetical tokens (handles 1, 2, or 3+ tokens safely)
    if paren_tokens and paren_fields:
        if len(paren_tokens) == 1:
            result[paren_fields[0]] = paren_tokens[0]
        elif len(paren_tokens) == 2 and len(paren_fields) >= 3:
            # e.g. "(Lily Peel)" -> first_name="Lily", maiden_name="Peel"
            result[paren_fields[0]] = paren_tokens[0]
            result[paren_fields[-1]] = paren_tokens[-1]
        else:
            # Assign first and last fields; join any middle tokens into second_name
            result[paren_fields[0]] = paren_tokens[0]
            if len(paren_fields) >= 3:
                result[paren_fields[1]] = " ".join(paren_tokens[1:-1]) or None
            result[paren_fields[-1]] = paren_tokens[-1]

    # 7. Fallback if a non-paren name has > 2 given tokens (keep extras in second_name)
    if not paren_tokens and len(outside_tokens) > len(outside_fields) >= 2:
        last_field = outside_fields[-1]
        if last_field != "_":
            result[last_field] = " ".join(outside_tokens[len(outside_fields) - 1 :])

    return result
# audit functions
