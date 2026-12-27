"""Dataset loading utilities for CSV, TSV, Excel, and JSON files."""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import pandas as pd


SUPPORTED_EXTENSIONS = {".csv", ".tsv", ".xlsx", ".xls", ".json"}


def _parse_date_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convert object/string columns whose names suggest dates into datetime if parseable."""
    date_hints = ("date", "time", "timestamp", "created_at", "updated_at")
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            continue
        if not (pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col])):
            continue
        col_lower = str(col).lower()
        if not any(hint in col_lower for hint in date_hints):
            continue
        sample = df[col].dropna()
        if sample.empty:
            continue
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        if parsed.notna().mean() >= 0.8:
            df[col] = pd.to_datetime(df[col], errors="coerce", format="mixed")
    return df


def _read_csv_with_fallback(source: Path | BinaryIO, sep: str = ",") -> pd.DataFrame:
    """Read CSV/TSV with UTF-8 then latin-1 encoding fallback."""
    try:
        return pd.read_csv(source, sep=sep, encoding="utf-8")
    except UnicodeDecodeError:
        if hasattr(source, "seek"):
            source.seek(0)
        return pd.read_csv(source, sep=sep, encoding="latin-1")


def load_dataset(source: str | Path | BinaryIO, filename: str | None = None) -> pd.DataFrame:
    """Load a tabular dataset from a file path or uploaded binary stream."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        ext = path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file format '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
            )
        if ext == ".csv":
            df = _read_csv_with_fallback(path, sep=",")
        elif ext == ".tsv":
            df = _read_csv_with_fallback(path, sep="\t")
        elif ext in {".xlsx", ".xls"}:
            df = pd.read_excel(path)
        else:
            df = pd.read_json(path)
    else:
        if not filename:
            raise ValueError("filename is required when loading from a stream.")
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file format '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
            )
        if ext == ".csv":
            df = _read_csv_with_fallback(source, sep=",")
        elif ext == ".tsv":
            df = _read_csv_with_fallback(source, sep="\t")
        elif ext in {".xlsx", ".xls"}:
            df = pd.read_excel(source)
        else:
            df = pd.read_json(source)

    if df.empty or len(df.columns) == 0:
        raise ValueError("Loaded dataset is empty.")

    # Normalize surrounding whitespace in column names.
    df.columns = [str(col).strip() for col in df.columns]
    return _parse_date_columns(df)
