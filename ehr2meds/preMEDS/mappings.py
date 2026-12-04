import logging
import polars as pl
from ehr2meds.preMEDS.timestamps import parse_date
from ehr2meds.preMEDS.utils import PLACEHOLDERS, as_integer, text_values

logger = logging.getLogger(__name__)

KEY, MATCHED = "__key", "__matched"


def apply_mapping(
    df: pl.DataFrame,
    map_table: pl.DataFrame,
    join_col: str,
    source_col: str,
    target_columns: dict[str, str | None],
    how: str = "inner",
    drop_source: bool = False,
) -> pl.DataFrame:
    """Join one or more columns from a mapping table onto a dataframe.

    ``target_columns`` maps one or more mapping-table columns to their output names; a null output name keeps the
    name. Keys are compared as whole numbers if either side is numeric, else as exact text; null, "" and "." never
    match. With ``how="inner"`` rows without a match are dropped, with ``how="left"`` they get null targets.
    """
    if how not in ("inner", "left"):
        raise ValueError(f"Mapping on {source_col!r}: how must be 'inner' or 'left', not {how!r}")
    if not target_columns:
        raise ValueError("target_columns must contain at least one column")
    outputs = {source: output if output is not None else source for source, output in target_columns.items()}
    if len(set(outputs.values())) != len(outputs):
        raise ValueError("Mapped columns must have unique output names")
    numeric = df.schema[source_col].is_numeric() or map_table.schema[join_col].is_numeric()
    left = df.with_columns(mapping_key(df, source_col, numeric).alias(KEY))
    if drop_source:
        left = left.drop(source_col)
    taken = [output for output in outputs.values() if output in left.columns]
    if taken:
        raise ValueError(f"Mapping on {source_col!r} would overwrite existing columns {taken}")

    right = (
        map_table.select(
            mapping_key(map_table, join_col, numeric).alias(KEY), *(pl.col(s).alias(o) for s, o in outputs.items())
        )
        .drop_nulls(KEY)
        .unique(maintain_order=True)
        .with_columns(pl.lit(True).alias(MATCHED))
    )
    conflicting = right.filter(pl.col(KEY).is_duplicated())[KEY].unique(maintain_order=True)
    if len(conflicting):
        raise ValueError(
            f"Mapping table key {join_col!r} has different values for the same key, e.g. {conflicting.head(5).to_list()}"
        )

    out = left.join(right, on=KEY, how="left", maintain_order="left")
    unmatched = out.filter(pl.col(MATCHED).is_null())[KEY]
    if len(unmatched):
        logger.warning(
            f"{len(unmatched):_} rows with {unmatched.n_unique():_} values of {source_col!r} have no match in the "
            f"mapping table; {'dropped' if how == 'inner' else 'kept with null targets'}"
        )
    if how == "inner":
        out = out.filter(pl.col(MATCHED))
    return out.drop(KEY, MATCHED)


def mapping_key(df: pl.DataFrame, column: str, numeric: bool) -> pl.Expr:
    if numeric:
        return as_integer(df, column)
    # Exact text, but placeholders never match.
    return pl.when(text_values(column).is_not_null()).then(pl.col(column).cast(pl.String))


def normalize_sor_id(column: str) -> pl.Expr:
    """SOR identifier as text, without spreadsheet wrapping (``="0123"``) or a float suffix (``123.0``)."""
    values = pl.col(column).cast(pl.String).str.strip_chars().str.replace(r'^="(.*)"$', "${1}").str.replace(r"\.0$", "")
    return pl.when(~values.is_in(PLACEHOLDERS)).then(values)


def add_sor_attributes(df: pl.DataFrame, sor_table: pl.DataFrame, config: dict) -> pl.DataFrame:
    """Map each SOR unit and date to its region and primary specialty; rows without a match get nulls."""
    sor_column, date_column = config["source_column"], config["source_date_column"]
    taken = [column for column in ("region", "specialty") if column in df.columns]
    if taken:
        raise ValueError(f"SOR mapping would overwrite existing columns {taken}")

    contacts = df.select(sor_column, date_column).unique(maintain_order=True)
    contacts = contacts.with_columns(
        normalize_sor_id(sor_column).alias("__sor_id"),
        # The day only: SOR periods are compared by date.
        parse_date(contacts, date_column, config.get("date_format"))[0].alias("__date"),
    )
    sor = sor_table.select(
        normalize_sor_id(config["join_on"]).alias("__sor_id"),
        "valid_from",
        "valid_to",
        "region",
        pl.col("primary_specialty").alias("specialty"),
    )
    in_period = (
        pl.col("__date").is_not_null()  # else an open-ended period would match an unreadable date
        & (pl.col("valid_from").is_null() | (pl.col("__date") >= pl.col("valid_from")))
        & (pl.col("valid_to").is_null() | (pl.col("__date") <= pl.col("valid_to")))
    )
    attributes = (
        contacts.join(sor, on="__sor_id")
        .filter(in_period)
        # The most recent period wins if periods overlap.
        .sort("valid_from", descending=True, nulls_last=True)
        .unique([sor_column, date_column], keep="first")
        .select(sor_column, date_column, "region", "specialty")
    )
    unmatched = contacts.filter(pl.col("__sor_id").is_not_null()).height - attributes.height
    if unmatched:
        logger.warning(f"{unmatched:_} SOR units and dates in {sor_column!r} have no valid SOR period or an unreadable date")
    return df.join(attributes, on=[sor_column, date_column], how="left", maintain_order="left")


MAPPING_STRATEGIES = {
    "sor": (add_sor_attributes, ("valid_from", "valid_to", "region", "primary_specialty")),
}
