"""Show the pandas and polars timestamps side by side: python -m tests.compare_timestamps

Delete together with tests/legacy_pandas once the port is merged.
"""

import datetime as dt
import logging
import polars as pl
import pyarrow as pa
import warnings
from ehr2meds.preMEDS.timestamps import add_timestamp_columns
from tests.legacy_pandas import timestamps as legacy

D = ["2020-01-05"]
CASES = {
    "date text": (
        {
            "d": [
                "2020-01-05",
                "2020/01/05",
                "20200105",
                "05/01/2020",
                "5/1/2020",
                "05-01-2020",
                "05.01.2020",
                "05JAN2020",
                "2020-01-05 13:45",
                "2020-01-05T13:45:00",
                "05JAN2020:13:45:00",
                " 2020-01-05 ",
                "31/02/2020",
                "garbage",
                ".",
                None,
            ]
        },
        {"date": "d"},
    ),
    "date text, ambiguous first value": ({"d": ["05/01/2020", "13/01/2020", "2020-01-05"]}, {"date": "d"}),
    "date text, configured format": ({"d": ["01052020", "2020-01-05"]}, {"date": "d", "format": "%m%d%Y"}),
    "time text": (
        {
            "d": D * 14,
            "t": [
                "12:34:56",
                "8:15:00",
                "12:34",
                "8:05",
                "12:34:56.5",
                " 12:34:56 ",
                "25:00:00",
                "-01:00:00",
                "1 day 02:00:00",
                "1234",
                "123456",
                "12",
                ".",
                None,
            ],
        },
        {"date": "d", "time": "t"},
    ),
    "time32 column": ({"d": D * 2, "t": pa.array([dt.time(12, 34, 56), None], pa.time32("s"))}, {"date": "d", "time": "t"}),
    "duration column": ({"d": D * 3, "t": pa.array([-60, 86400, 60], pa.duration("s"))}, {"date": "d", "time": "t"}),
    "hour + minute": (
        {
            "d": D * 9,
            "h": ["8", "24", "-1", "7.5", "8", "8", None, "9", "08"],
            "m": ["60", "30", "30", "30", None, "7.5", "30", " 15 ", "05"],
        },
        {"date": "d", "hour": "h", "minute": "m"},
    ),
    "hour float": ({"d": D * 3, "h": [8.0, 7.5, None]}, {"date": "d", "hour": "h"}),
    "integer date column": ({"d": [20200105]}, {"date": "d"}),
    "numeric time column": ({"d": D, "t": [830]}, {"date": "d", "time": "t"}),
    "minute without hour": ({"d": D, "m": [30]}, {"date": "d", "minute": "m"}),
}


def as_text(series: pl.Series) -> pl.Series:
    return pl.Series(series.name, [None if value is None else str(value) for value in series.to_list()], pl.String)


def compare(columns: dict, config: dict) -> pl.DataFrame:
    table = pa.table(columns)
    inputs = pl.DataFrame([as_text(column) for column in pl.from_arrow(table)])
    try:
        expected = as_text(pl.from_pandas(legacy.add_timestamp_columns(table.to_pandas(), {"ts": config})["ts"]))
    except Exception as error:
        expected = pl.repeat(f"ERROR: {error}", table.num_rows, eager=True)
    try:
        actual = as_text(add_timestamp_columns(pl.from_arrow(table), {"ts": config})["ts"])
    except Exception as error:
        actual = pl.repeat(f"ERROR: {error}", table.num_rows, eager=True)
    differs = pl.Series(["≠" if a != b else "" for a, b in zip(expected, actual)])
    return inputs.with_columns(pandas=expected, polars=actual, diff=differs)


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")
    with pl.Config(
        tbl_rows=-1,
        tbl_cols=-1,
        fmt_str_lengths=80,
        tbl_width_chars=200,
        tbl_hide_dataframe_shape=True,
        tbl_hide_column_data_types=True,
    ):
        for name, (columns, config) in CASES.items():
            print(f"\n{name}  {config}")
            print(compare(columns, config))
