"""preMEDS timestamps: compared with the pandas version where it behaves as intended, else tested against the spec."""

import datetime as dt
import logging
import polars as pl
import pyarrow as pa
import pytest
from ehr2meds.preMEDS.timestamps import add_timestamp_columns
from omegaconf import OmegaConf
from tests.legacy_pandas import timestamps as legacy
from tests.parity import assert_same

D = dt.datetime


def timestamps(columns: dict, config: dict) -> list:
    return add_timestamp_columns(pl.from_arrow(pa.table(columns)), {"ts": config})["ts"].to_list()


# Where pandas is right: clean ISO dates with HH:MM:SS, time-type columns, and in-range hour/minute.
@pytest.mark.parametrize(
    "columns, config",
    [
        ({"d": ["2020-01-05", "2020-02-29", None], "t": ["12:34:56", "08:15:00.5", None]}, {"date": "d", "time": "t"}),
        (
            {"d": ["2020-01-05"] * 3, "t": pa.array([dt.time(12, 34, 56), dt.time(0, 0, 30), None], pa.time32("s"))},
            {"date": "d", "time": "t"},
        ),
        ({"d": ["2020-01-05"] * 4, "h": [8, 23, None, 0], "m": [30, 59, 15, None]}, {"date": "d", "hour": "h", "minute": "m"}),
        ({"d": pa.array([D(2020, 1, 5), None], pa.timestamp("us"))}, {"date": "d"}),
    ],
)
def test_matches_pandas_on_clean_input(columns, config):
    table = pa.table(columns)
    # Only the timestamp: pandas reads the integer inputs with nulls as float.
    expected = legacy.add_timestamp_columns(table.to_pandas(), {"ts": config})[["ts"]]
    assert_same(expected, add_timestamp_columns(pl.from_arrow(table), {"ts": config}).select("ts"))


def test_every_known_date_format_is_read_day_first():
    dates = ["2020-01-05", "2020/01/05", "20200105", "05/01/2020", "5/1/2020", "05-01-2020", "05.01.2020", "05JAN2020"]
    assert timestamps({"d": dates}, {"date": "d"}) == [D(2020, 1, 5)] * len(dates)


def test_a_time_of_day_in_the_date_is_kept_without_a_separate_time(caplog):
    dates = ["2020-01-05 13:45:00", "2020-01-05T13:45", "05JAN2020:13:45:00", "2020-01-05 25:00", "2020-01-05"]
    with caplog.at_level(logging.WARNING):
        out = timestamps({"d": dates}, {"date": "d"})
    assert out == [D(2020, 1, 5, 13, 45)] * 3 + [D(2020, 1, 5)] * 2
    assert "1 values in 'd' have a time of day that can't be read" in caplog.text


@pytest.mark.parametrize(
    "dates, config",
    [
        (pa.array([D(2020, 1, 5, 13, 45)], pa.timestamp("ns")), {"date": "d"}),
        (["05012020 13:45"], {"date": "d", "format": "%d%m%Y %H:%M"}),
    ],
    ids=["datetime column", "configured format"],
)
def test_datetimes_keep_their_time(dates, config):
    assert timestamps({"d": dates}, config) == [D(2020, 1, 5, 13, 45)]


def test_a_separate_time_wins_and_the_date_columns_own_time_is_reported(caplog):
    dates = ["2020-01-05 13:45", "2020-01-05 00:00", "2020-01-05", "2020-01-05 25:00"]
    with caplog.at_level(logging.WARNING):
        out = timestamps({"d": dates, "h": ["9"] * 4}, {"date": "d", "hour": "h"})
    assert out == [D(2020, 1, 5, 9)] * 4
    assert "2 values in 'd' have a time of day, which is ignored because 'h' is configured" in caplog.text


def test_configured_format_wins():
    assert timestamps({"d": ["01052020", "2020-01-05"]}, {"date": "d", "format": "%m%d%Y"}) == [D(2020, 1, 5), None]


def test_a_list_of_formats_is_tried_in_order():
    # A ListConfig, as Hydra passes it, not a Python list.
    formats = OmegaConf.create(["%d%m%Y", "%Y-%m-%d"])
    days = timestamps({"d": ["05012020", "2020-01-06", ".", "2020/01/07"]}, {"date": "d", "format": formats})
    assert days == [D(2020, 1, 5), D(2020, 1, 6), None, None]


def test_two_digit_years_are_not_read_without_a_configured_format(caplog):
    dates = ["05/01/20", "05.01.20", "31/12/99", "05JAN20", "05/01/2020"]
    with caplog.at_level(logging.WARNING):
        out = timestamps({"d": dates}, {"date": "d"})
    assert out == [None] * 4 + [D(2020, 1, 5)]  # not year 20 or 0005-01-20
    assert "4 values in 'd' match no date format" in caplog.text


def test_bad_dates_give_a_null_timestamp_and_a_warning(caplog):
    with caplog.at_level(logging.WARNING):
        out = timestamps({"d": ["2020-01-05", "31/02/2020", "garbage", None]}, {"date": "d"})
    assert out == [D(2020, 1, 5), None, None, None]
    assert "2 values in 'd' match no date format" in caplog.text


def test_a_bad_end_date_keeps_the_row_and_its_start():
    df = pl.DataFrame({"start": ["2020-01-05", "2020-01-06"], "end": ["2020-01-07", "garbage"]})
    out = add_timestamp_columns(df, {"start_timestamp": {"date": "start"}, "end_timestamp": {"date": "end"}})
    assert out["start_timestamp"].to_list() == [D(2020, 1, 5), D(2020, 1, 6)]
    assert out["end_timestamp"].to_list() == [D(2020, 1, 7), None]


def test_text_times_accept_partial_times_and_null_invalid_ones(caplog):
    times = ["12:34:56", "8:15:00", "12:34", "8:05", "12:34:56.5", "25:00:00", "-01:00:00", "1234", "12", "garbage", None]
    with caplog.at_level(logging.WARNING):
        out = timestamps({"d": ["2020-01-05"] * len(times), "t": times}, {"date": "d", "time": "t"})
    day = D(2020, 1, 5)
    assert out == [
        D(2020, 1, 5, 12, 34, 56),
        D(2020, 1, 5, 8, 15),
        D(2020, 1, 5, 12, 34),
        D(2020, 1, 5, 8, 5),
        D(2020, 1, 5, 12, 34, 56, 500000),
        *[day] * 6,  # invalid or missing time: the date at midnight
    ]
    assert "5 values in 't' are not valid times" in caplog.text


@pytest.mark.parametrize(
    "time", [pa.array([45296], pa.duration("s")), pa.array([dt.time(12, 34, 56)], pa.time64("us"))], ids=["duration", "time64"]
)
def test_time_type_columns(time):
    assert timestamps({"d": ["2020-01-05"], "t": time}, {"date": "d", "time": "t"}) == [D(2020, 1, 5, 12, 34, 56)]


def test_out_of_range_durations_are_null():
    time = pa.array([-60, 86400, 60], pa.duration("s"))
    assert timestamps({"d": ["2020-01-05"] * 3, "t": time}, {"date": "d", "time": "t"}) == [
        D(2020, 1, 5),
        D(2020, 1, 5),
        D(2020, 1, 5, 0, 1),
    ]


def test_hour_minute_ignore_invalid_parts_and_everything_finer(caplog):
    hours = ["8", "24", "-1", "7.5", "8", "8", None, "9"]
    minutes = ["60", "30", "30", "30", None, "7.5", "30", " 15 "]
    with caplog.at_level(logging.WARNING):
        out = timestamps(
            {"d": ["2020-01-05"] * 8, "h": hours, "m": minutes},
            {"date": "d", "hour": "h", "minute": "m"},
        )
    day = D(2020, 1, 5)
    assert out == [D(2020, 1, 5, 8), day, day, day, D(2020, 1, 5, 8), D(2020, 1, 5, 8), day, D(2020, 1, 5, 9, 15)]
    assert "3 values in 'h' are not whole numbers from 0 to 23" in caplog.text
    assert "2 values in 'm' are not whole numbers from 0 to 59" in caplog.text


def test_null_date_gives_null_timestamp_whatever_the_time():
    assert timestamps({"d": [None, "."], "t": ["12:00", "12:00"]}, {"date": "d", "time": "t"}) == [None, None]


@pytest.mark.parametrize(
    "columns, config, message",
    [
        ({"t": [830]}, {"time": "t"}, "numeric"),
        ({"m": [30]}, {"minute": "m"}, "hour"),
        ({"t": ["12:00"], "h": [1]}, {"time": "t", "hour": "h"}, "not both"),
    ],
)
def test_config_errors(columns, config, message):
    with pytest.raises(ValueError, match=message):
        timestamps({"d": ["2020-01-05"], **columns}, {"date": "d", **config})


def test_output_may_reuse_the_date_column_name():
    df = pl.DataFrame({"d": ["2020-01-05"], "h": [8]})
    out = add_timestamp_columns(df, {"d": {"date": "d", "hour": "h"}})
    assert out.columns == ["d", "h"]
    assert out["d"].to_list() == [D(2020, 1, 5, 8)]
