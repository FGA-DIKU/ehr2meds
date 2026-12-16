"""Awkward input values shared by the pandas-vs-polars tests.

The table is typed once in pyarrow and converted the way each version reads parquet:
``to_pandas()`` for the pandas code, ``pl.from_arrow`` for the polars code.
Add a value here, not in a single test, so every function is compared on it.
"""

import datetime as dt
import pandas as pd
import polars as pl
import pyarrow as pa

UTC = dt.timezone.utc

EDGE_CASES = {
    # Text as read from CSV exports: numeric look-alikes, padding, blanks and NA spellings.
    "text": pa.array(["5", "5.0", "05", " 5 ", "", None, "NA", "ALCC01"]),
    "integer": pa.array([5, 0, -1, None, 101, 5, 2**40, 7], pa.int64()),
    "float": pa.array([5.0, 5.5, 0.0, None, float("nan"), -1.0, 1e10, 7.0]),
    "boolean": pa.array([True, False, None, True, False, True, False, True]),
    "date_text": pa.array(
        ["2020-01-05", "2020-01-05 13:45:00", "20200105", "05/01/2020", "05-01-2020", "05.01.2020", "05JAN2020", None]
    ),
    "time_text": pa.array(["12:34:56", "12:34", "00:00:00", "23:59:59", "25:00:00", "", None, "12:34:56.5"]),
    "time32": pa.array(
        [dt.time(12, 34, 56), dt.time(0, 0, 30), dt.time(0), None, dt.time(23, 59, 59), dt.time(8), dt.time(1), dt.time(2)],
        pa.time32("s"),
    ),
    "hour": pa.array([0, 12, 23, 24, None, -1, 7, 7], pa.int64()),
    "datetime_tz": pa.array(
        [dt.datetime(2020, 1, 5, 23, 30, tzinfo=UTC), None] + [dt.datetime(2020, 6, 1, tzinfo=UTC)] * 6,
        pa.timestamp("us", tz="Europe/Copenhagen"),
    ),
}


def edge_case_table(*columns: str) -> pa.Table:
    """The edge-case columns asked for, or all of them."""
    return pa.table({name: EDGE_CASES[name] for name in columns or EDGE_CASES})


def as_pandas(table: pa.Table) -> pd.DataFrame:
    return table.to_pandas()


def as_polars(table: pa.Table) -> pl.DataFrame:
    return pl.from_arrow(table)
