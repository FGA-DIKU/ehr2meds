import logging
import polars as pl
import polars.selectors as cs
from ehr2meds.preMEDS.constants import (
    LOCAL_TIMEZONE,
    MANDATORY_COLUMNS,
    ROW_INDEX,
    SUBJECT_ID,
)
from typing import Dict

logger = logging.getLogger(__name__)

# Text that stands for a missing value in every text column.
PLACEHOLDERS = ["", "."]


def add_row_idx(df: pl.DataFrame, start: int = 0) -> pl.DataFrame:
    """Add a stable, contiguous source-row index to a preMEDS chunk."""
    return df.with_columns(pl.int_range(start, start + df.height, dtype=pl.Int64).alias(ROW_INDEX))


def map_pids_to_ints(df: pl.DataFrame, subject_id_mapping: Dict[str, int]) -> pl.DataFrame:
    """Map patient IDs to integers by their exact text; rows with IDs not in the mapping are dropped."""
    ids = df.select(subject_id_text(df, SUBJECT_ID)).to_series()
    mapped = ids.replace_strict(subject_id_mapping, default=None, return_dtype=pl.Int64)
    missing = ids.filter(mapped.is_null())
    if len(missing):
        logger.warning(f"Dropping {len(missing):_} rows with {missing.n_unique():_} subject IDs that are not in the mapping")
    return df.with_columns(mapped.alias(SUBJECT_ID)).drop_nulls(SUBJECT_ID)


def subject_id_text(df: pl.DataFrame, column: str) -> pl.Expr:
    """Patient IDs as exact text; placeholders are null. Float IDs are an error: a float may not hold the ID as written."""
    dtype = df.schema[column]
    if dtype.is_float():
        raise ValueError(f"Subject IDs in {column!r} are stored as {dtype}; store them as text or integers")
    ids = pl.col(column).cast(pl.String)
    return pl.when(~ids.is_in(PLACEHOLDERS)).then(ids)


def clean_data(df: pl.DataFrame, tracker) -> pl.DataFrame:
    """Remove rows without a subject, then duplicate rows (within this chunk)."""
    before = df.height
    df = df.drop_nulls([col for col in MANDATORY_COLUMNS if col in df.columns])
    tracker.record_change("Mandatory-column filtering", df.height - before)

    before = df.height
    # row_idx is always unique, so don't consider that column
    df = df.unique(subset=[col for col in df.columns if col != ROW_INDEX], keep="first", maintain_order=True)
    tracker.record_change("Deduplication", df.height - before)
    return df


def text_values(column: str) -> pl.Expr:
    """Stripped text, with placeholders as null."""
    values = pl.col(column).cast(pl.String).str.strip_chars()
    return pl.when(~values.is_in(PLACEHOLDERS)).then(values)


def as_number(df: pl.DataFrame, column: str) -> pl.Expr:
    """Float64 of a numeric, bool or text column; text that isn't a number and NaN become null."""
    dtype = df.schema[column]
    if dtype == pl.String:
        return text_values(column).cast(pl.Float64, strict=False).fill_nan(None)
    if dtype.is_numeric() or dtype == pl.Boolean:
        return pl.col(column).cast(pl.Float64).fill_nan(None)
    raise ValueError(f"Column {column!r} of type {dtype} cannot be read as numbers")


def as_integer(df: pl.DataFrame, column: str) -> pl.Expr:
    """Int64 of integer-like values (``5``, ``5.0``, ``"05"``, ``" 5 "``); anything else becomes null."""
    dtype = df.schema[column]
    if dtype.is_integer():
        return pl.col(column).cast(pl.Int64)  # not through Float64, which loses precision above 2**53
    number = as_number(df, column)
    # Non-strict: infinity and numbers beyond the Int64 range become null instead of stopping the run.
    integer = pl.when(number % 1 == 0).then(number.cast(pl.Int64, strict=False))
    if dtype == pl.String:
        # Whole-number text is read directly, for the same reason; Float64 only for text like "5.0".
        return pl.coalesce(text_values(column).cast(pl.Int64, strict=False), integer)
    return integer


def warn_nulled(df: pl.DataFrame, column: str, result: pl.Expr, reason: str) -> None:
    """Say which values a conversion turned into null, other than nulls, NaN and placeholders."""
    dtype = df.schema[column]
    present = text_values(column) if dtype == pl.String else pl.col(column)
    present = present.fill_nan(None) if dtype.is_float() else present
    warn_where(df, column, present.is_not_null() & result.is_null(), reason)


def warn_where(df: pl.DataFrame, column: str, condition: pl.Expr, reason: str) -> None:
    """Say how many values of the column meet the condition, with examples."""
    failed = df.filter(condition)[column]
    if len(failed):
        examples = [str(value) for value in failed.unique(maintain_order=True).head(5).to_list()]
        logger.warning(f"{len(failed):_} values in {column!r} {reason}, e.g. {examples}")


def normalize_integer_columns(df: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
    """Convert integer-like values (``5``, ``5.0``, ``"05"``, ``" 5 "``) to Int64; other values become null."""
    for column in columns:
        if column not in df.columns:
            continue
        integer = as_integer(df, column)
        warn_nulled(df, column, integer, "are not integers")
        df = df.with_columns(integer.alias(column))
    return df


def normalize_text_columns(df: pl.DataFrame) -> pl.DataFrame:
    """Strip and uppercase every text column; placeholders such as "" and "." become null."""
    text = df.select(cs.string(include_categorical=True)).columns
    return df.with_columns(text_values(column).str.to_uppercase() for column in text)


def apply_value_map(df: pl.DataFrame, value_map_cfg: dict) -> pl.DataFrame:
    """Replace listed values with text or null; other values are kept.

    Text keys match the stripped, uppercased text of a text column. Integer keys match integer-like values
    (``5``, ``5.0``, ``"05"``) of a numeric or text column, which then becomes text with integers written as ``5``.
    """
    for column, mapping in value_map_cfg.items():
        if column not in df.columns:
            continue
        dtype = df.schema[column]
        if any(value is not None and not isinstance(value, str) for value in mapping.values()):
            raise ValueError(f"value_map for {column!r} must map to text or null: {mapping}")

        if all(isinstance(key, str) for key in mapping) and dtype == pl.String:
            key = pl.col(column).str.strip_chars().str.to_uppercase()
            out = pl.col(column)
            mapping = {k.strip().upper(): v for k, v in mapping.items()}
        elif all(type(key) is int for key in mapping) and (dtype.is_numeric() or dtype == pl.String):
            key = as_integer(df, column)
            unmapped = pl.col(column) if dtype == pl.String else as_number(df, column)
            out = pl.coalesce(key.cast(pl.String), unmapped.cast(pl.String))
        else:
            raise ValueError(f"value_map for {type(dtype).__name__} column {column!r} needs all-text or all-integer keys")

        for k, v in mapping.items():
            out = pl.when(key == k).then(pl.lit(v, pl.String)).otherwise(out)
        df = df.with_columns(out.alias(column))
    return df


def validate_subject_id(df: pl.DataFrame) -> None:
    """Checks that the subject_id column exists and is an integer"""
    if SUBJECT_ID not in df.columns:
        raise ValueError(f"Missing required column: {SUBJECT_ID}")
    if not df.schema[SUBJECT_ID].is_integer():
        raise ValueError(
            f"{SUBJECT_ID} column must be of integer type\n\
                Hint: Use the subject_id_mapping configuration to map string IDs to integers."
        )


def remove_timezones(df: pl.DataFrame) -> pl.DataFrame:
    """Convert timezone-aware datetime columns to local time without a timezone."""
    aware = [col for col, dtype in df.schema.items() if isinstance(dtype, pl.Datetime) and dtype.time_zone]
    return df.with_columns(pl.col(aware).dt.convert_time_zone(LOCAL_TIMEZONE).dt.replace_time_zone(None))
