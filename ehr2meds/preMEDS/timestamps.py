"""Construction of complete timestamps from separate date and time columns."""

import polars as pl
from ehr2meds.preMEDS.utils import as_integer, text_values, warn_nulled

# Tried in order when no format is configured. Separated dates are day-first (Danish standard); the
# year-first shapes can't be mistaken for them, so the order can't produce a wrong date.
DATE_FORMATS = ("%Y-%m-%d", "%Y/%m/%d", "%Y%m%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d%b%Y")


def add_timestamp_columns(df: pl.DataFrame, timestamp_config: dict) -> pl.DataFrame:
    """Combine each date with as much valid time information as is available.

    A date that matches no format gives a null timestamp for that column only; the row is kept.
    A missing or invalid time counts as midnight.
    """
    for output_column, config in timestamp_config.items():
        # Parsed once into temporary columns, since the warnings need them too.
        date, time = parse_date(df, config["date"], config.get("format")), time_of_day(df, config)
        df = df.with_columns(date.alias("_date"), time.alias("_time"))
        warn_nulled(df, config["date"], pl.col("_date"), "match no date format")
        if "time" in config:
            warn_nulled(df, config["time"], pl.col("_time"), "are not valid times")
        timestamp = pl.col("_date") + pl.col("_time").fill_null(pl.duration())
        df = df.with_columns(timestamp.cast(pl.Datetime("us")).alias(output_column)).drop("_date", "_time", strict=False)
    return df


def parse_date(df: pl.DataFrame, column: str, date_format) -> pl.Expr:
    """Midnight of each date; values that match no format become null.

    ``date_format`` is one format or a list tried in order; without it, DATE_FORMATS are tried.
    """
    dtype = df.schema[column]
    if dtype == pl.Date or isinstance(dtype, pl.Datetime):
        return pl.col(column).cast(pl.Date).cast(pl.Datetime("us"))
    if dtype != pl.String:
        raise ValueError(f"Date column {column!r} has type {dtype}; expected text, date or datetime")

    values = text_values(column)
    if date_format:
        formats = [date_format] if isinstance(date_format, str) else date_format
        parsed = (values.str.to_datetime(fmt, strict=False, time_unit="us").dt.date() for fmt in formats)
        return pl.coalesce(parsed).cast(pl.Datetime("us"))
    # A trailing time of day is ignored: "2020-01-05 13:45", "2020-01-05T13:45", SAS "05JAN2020:13:45:00".
    values = values.str.replace(r"[ T:]\d{1,2}:\d{2}.*$", "")
    return pl.coalesce(values.str.to_date(fmt, strict=False) for fmt in DATE_FORMATS).cast(pl.Datetime("us"))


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
        values = text_values(column)
        time = pl.coalesce(values.str.to_time(fmt, strict=False) for fmt in ("%H:%M:%S%.f", "%H:%M"))
    else:
        raise ValueError(f"Time column {column!r} has numeric type {dtype}; configure it as hour, minute or second")
    # A Time is nanoseconds since midnight.
    return pl.duration(microseconds=time.cast(pl.Int64) // 1000)
