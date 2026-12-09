"""Construction of complete timestamps from a date column and, optionally, separate time columns."""

import polars as pl
from ehr2meds.preMEDS.utils import as_integer, text_values, warn_nulled, warn_where

# Tried in order when no format is configured. Separated dates are day-first (Danish standard). Years must have
# four digits, so the year-first shapes can't be mistaken for them and the order can't produce a wrong date.
DATE_FORMATS = ("%Y-%m-%d", "%Y/%m/%d", "%Y%m%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d%b%Y")


def add_timestamp_columns(df: pl.DataFrame, timestamp_config: dict) -> pl.DataFrame:
    """Combine each date with as much valid time information as is available.

    Without a separate time, the date column's own time of day is used (``"2020-01-05 13:45"``). With one, the date
    column only gives the day, and its own time is ignored with a warning.
    A date that matches no format gives a null timestamp for that column only; the row is kept.
    A missing or invalid time counts as midnight.
    """
    for output_column, config in timestamp_config.items():
        column = config["date"]
        date, own_time, has_time = parse_date(df, column, config.get("format"))
        separate = [config[name] for name in ("time", "hour", "minute", "second") if name in config]
        time = time_of_day(df, config) if separate else own_time
        # Parsed once into temporary columns, since the warnings need them too.
        df = df.with_columns(
            date.alias("_date"), own_time.alias("_own_time"), has_time.alias("_has_time"), time.alias("_time")
        )
        warn_nulled(df, column, pl.col("_date"), "match no date format")
        if "time" in config:
            warn_nulled(df, config["time"], pl.col("_time"), "are not valid times")
        dated = pl.col("_date").is_not_null() & pl.col("_has_time")
        if separate:
            ignored = dated & (pl.col("_own_time").is_null() | (pl.col("_own_time") != pl.duration()))
            warn_where(df, column, ignored, f"have a time of day, which is ignored because {separate[0]!r} is configured")
        else:
            warn_where(df, column, dated & pl.col("_own_time").is_null(), "have a time of day that can't be read")
        timestamp = pl.col("_date") + pl.col("_time").fill_null(pl.duration())
        df = df.with_columns(timestamp.cast(pl.Datetime("us")).alias(output_column))
        df = df.drop("_date", "_own_time", "_has_time", "_time")
    return df


def parse_date(df: pl.DataFrame, column: str, date_format) -> tuple[pl.Expr, pl.Expr, pl.Expr]:
    """The day at midnight; the column's own time of day; and whether the value has a time of day at all.

    The day is null where a value matches no format, the time where the value has none or it can't be read.
    ``date_format`` is one format or a list tried in order; without it, DATE_FORMATS are tried.
    """
    dtype = df.schema[column]
    if dtype == pl.Date:
        return pl.col(column).cast(pl.Datetime("us")), pl.lit(None, pl.Duration("us")), pl.lit(False)
    if isinstance(dtype, pl.Datetime):
        return split_datetime(pl.col(column).cast(pl.Datetime("us")))
    if dtype != pl.String:
        raise ValueError(f"Date column {column!r} has type {dtype}; expected text, date or datetime")

    values = text_values(column)
    if date_format:
        formats = [date_format] if isinstance(date_format, str) else date_format
        return split_datetime(pl.coalesce(values.str.to_datetime(fmt, strict=False, time_unit="us") for fmt in formats))
    # A time of day at the end: "2020-01-05 13:45", "2020-01-05T13:45", SAS "05JAN2020:13:45:00".
    trailing_time = r"[ T:](\d{1,2}:\d{2}.*)$"
    dates = (values.str.replace(trailing_time, "").str.to_date(fmt, strict=False) for fmt in DATE_FORMATS)
    # %Y also reads 1-3 digit years: "05/01/20" would be 0005-01-20. Two-digit years need a configured %y format.
    day = pl.coalesce(pl.when(date.dt.year() >= 1000).then(date) for date in dates)
    time_text = values.str.extract(trailing_time, 1)
    return day.cast(pl.Datetime("us")), as_duration(time_from_text(time_text)), time_text.is_not_null()


def split_datetime(value: pl.Expr) -> tuple[pl.Expr, pl.Expr, pl.Expr]:
    day = value.dt.truncate("1d")
    return day, value - day, value.is_not_null()


def time_from_text(values: pl.Expr) -> pl.Expr:
    return pl.coalesce(values.str.to_time(fmt, strict=False) for fmt in ("%H:%M:%S%.f", "%H:%M"))


def as_duration(time: pl.Expr) -> pl.Expr:
    # A Time is nanoseconds since midnight.
    return pl.duration(microseconds=time.cast(pl.Int64) // 1000)


def time_of_day(df: pl.DataFrame, config: dict) -> pl.Expr:
    """Time since midnight as a Duration; null where the time is missing or invalid."""
    parts = ("hour", "minute", "second")
    components = [name for name in parts if name in config]
    if "time" in config and components:
        raise ValueError("Configure either time or hour/minute/second columns, not both")
    if "time" in config:
        return text_time(df, config["time"])
    if components != list(parts[: len(components)]):
        raise ValueError(f"{components[0]!r} is configured without the coarser parts; configure hour first")

    total, resolved = pl.duration(), pl.lit(True)
    for name in components:
        maximum = 23 if name == "hour" else 59
        integer = as_integer(df, config[name])
        value = pl.when(integer.is_between(0, maximum)).then(integer)
        warn_nulled(df, config[name], value, f"are not whole numbers from 0 to {maximum}")
        # Once a part is missing or invalid, the finer parts are ignored too.
        resolved = resolved & value.is_not_null()
        total = total + pl.when(resolved).then(pl.duration(**{f"{name}s": value})).otherwise(pl.duration())
    return total


def text_time(df: pl.DataFrame, column: str) -> pl.Expr:
    dtype = df.schema[column]
    if isinstance(dtype, pl.Duration):
        duration = pl.col(column).cast(pl.Duration("us"))
        return pl.when((duration >= pl.duration()) & (duration < pl.duration(days=1))).then(duration)
    if dtype == pl.Time:
        time = pl.col(column)
    elif dtype == pl.String:
        time = time_from_text(text_values(column))
    else:
        raise ValueError(f"Time column {column!r} has numeric type {dtype}; configure it as hour, minute or second")
    return as_duration(time)
