"""preMEDS utils: compared with the pandas version where it behaves as intended, else tested against the spec."""

import datetime as dt
import logging
import polars as pl
import pytest
from ehr2meds.preMEDS import utils
from tests.edge_cases import as_pandas, as_polars, edge_case_table
from tests.legacy_pandas import utils as legacy
from tests.parity import assert_same


class Tracker:
    def __init__(self):
        self.changes = {}

    def record_change(self, stage, delta):
        self.changes[stage] = delta


# add_row_idx: same as pandas.
def test_add_row_idx_matches_pandas():
    table = edge_case_table("text", "float")
    expected = legacy.add_row_idx(as_pandas(table), start=5)
    assert_same(expected, utils.add_row_idx(as_polars(table), start=5))


# map_pids_to_ints: IDs are matched exactly as stored; pandas only agrees for IDs that don't pass through float.
def test_map_pids_to_ints_matches_pandas_on_text_ids():
    table = edge_case_table("text", "date_text").rename_columns(["subject_id", "date_text"])
    mapping = {"5": 0, "05": 1, "ALCC01": 2}
    expected = legacy.map_pids_to_ints(as_pandas(table), mapping)
    assert_same(expected, utils.map_pids_to_ints(as_polars(table), mapping))


def test_map_pids_to_ints_keeps_ids_untouched(caplog):
    df = pl.DataFrame({"subject_id": [5, None, 7, 5, 9]})  # integer IDs with a null: pandas dropped every row
    with caplog.at_level(logging.WARNING):
        out = utils.map_pids_to_ints(df, {"5": 0, "7": 1, "5.0": 99})
    assert out["subject_id"].to_list() == [0, 1, 0]
    assert "2 rows with 2 subject IDs" in caplog.text


def test_map_pids_to_ints_drops_placeholder_ids():
    df = pl.DataFrame({"subject_id": ["5", ".", ""]})
    assert utils.map_pids_to_ints(df, {"5": 0, ".": 1, "": 2})["subject_id"].to_list() == [0]


def test_map_pids_to_ints_does_not_strip_or_pad():
    df = pl.DataFrame({"subject_id": [" 5", "05", "5"]})
    assert utils.map_pids_to_ints(df, {"5": 0})["subject_id"].to_list() == [0]


# clean_data: only a missing subject drops a row; code and time are left to MEDS-extract (null time = static event).
def test_clean_data_drops_only_missing_subjects_and_duplicates():
    df = pl.DataFrame(
        {
            "subject_id": [1, 1, 1, None, 2],
            "code": ["SEX//F", "SEX//F", None, "A", "B"],
            "timestamp": [None, None, None, dt.datetime(2020, 1, 1), dt.datetime(2020, 1, 1)],
            "row_idx": [0, 1, 2, 3, 4],
        }
    )
    tracker = Tracker()
    out = utils.clean_data(df, tracker)
    assert out["row_idx"].to_list() == [0, 2, 4]
    assert tracker.changes == {"Mandatory-column filtering": -1, "Deduplication": -1}


def test_clean_data_dedup_matches_pandas_without_subject_column():
    table = edge_case_table("text", "date_text")
    expected = legacy.clean_data(as_pandas(table), Tracker())
    assert_same(expected, utils.clean_data(as_polars(table), Tracker()))


# normalize_integer_columns: integer-like values become Int64; others become null, with a warning.
@pytest.mark.parametrize("column", ["text", "integer", "float", "hour"])
def test_normalize_integer_columns_matches_pandas(column):
    table = edge_case_table(column)
    expected = legacy.normalize_integer_columns(as_pandas(table), [column])
    assert_same(expected, utils.normalize_integer_columns(as_polars(table), [column]))


def test_normalize_integer_columns_warns_about_values_it_nulls(caplog):
    df = pl.DataFrame({"c": ["5", "5.5", "ABC", "", ".", None]})
    with caplog.at_level(logging.WARNING):
        out = utils.normalize_integer_columns(df, ["c"])
    assert out["c"].to_list() == [5, None, None, None, None, None]
    assert "2 values in 'c' are not integers" in caplog.text  # placeholders are nulls, not failures


def test_normalize_integer_columns_bool_and_unsupported_types():
    df = as_polars(edge_case_table("boolean", "datetime_tz"))
    assert utils.normalize_integer_columns(df, ["boolean"])["boolean"].to_list() == [1, 0, None, 1, 0, 1, 0, 1]
    with pytest.raises(ValueError, match="datetime_tz"):
        utils.normalize_integer_columns(df, ["datetime_tz"])


# normalize_text_columns: strip and uppercase every text column; "" and "." become null.
def test_normalize_text_columns():
    df = pl.DataFrame({"a": [" ab ", "", " . ", "NA", None, "æx"], "n": [1, 2, 3, 4, 5, 6]})
    out = utils.normalize_text_columns(df)
    assert out["a"].to_list() == ["AB", None, None, "NA", None, "ÆX"]
    assert out["n"].to_list() == df["n"].to_list()


def test_normalize_text_columns_matches_pandas_without_placeholders():
    table = edge_case_table("date_text", "float")
    expected = legacy.normalize_code_columns(as_pandas(table))
    assert_same(expected, utils.normalize_text_columns(as_polars(table)))


# apply_value_map: text keys -> text or null; integer keys -> text or null. Anything else is a config error.
def test_value_map_text_keys_match_normalized_text():
    df = pl.DataFrame({"time_end": [" . ", "na", "12:00", None]})
    out = utils.apply_value_map(df, {"time_end": {".": None, "NA": None, "12:00": "NOON"}})
    assert out["time_end"].to_list() == [None, None, "NOON", None]


@pytest.mark.parametrize("column", ["text", "integer", "float", "hour"])
def test_value_map_integer_keys_match_pandas(column):
    table = edge_case_table(column)
    config = {column: {5: "ATA1", 0: "ATA3", 12: None}}
    expected = legacy.apply_value_map(as_pandas(table), config)
    assert_same(expected, utils.apply_value_map(as_polars(table), config))


def test_value_map_writes_unmapped_integers_the_same_way_for_any_column_type():
    for df in (
        pl.DataFrame({"c": [1, 7, None]}),
        pl.DataFrame({"c": [1.0, 7.0, None]}),
        pl.DataFrame({"c": ["1", "7.0", None]}),
    ):
        assert utils.apply_value_map(df, {"c": {1: "ATA1"}})["c"].to_list() == ["ATA1", "7", None]


@pytest.mark.parametrize(
    "column, config",
    [
        ("text", {5: 50}),  # integer key needs a text or null value
        ("integer", {"5": "X"}),  # text key on a numeric column
        ("text", {1.5: "X"}),  # float key
        ("text", {1: "X", "A": "Y"}),  # mixed key types
        ("boolean", {1: "X"}),  # integer key on a bool column
    ],
)
def test_value_map_rejects_other_configs(column, config):
    with pytest.raises(ValueError, match=column):
        utils.apply_value_map(as_polars(edge_case_table(column)), {column: config})


def test_value_map_skips_missing_columns():
    df = pl.DataFrame({"a": [1]})
    assert utils.apply_value_map(df, {"b": {1: "X"}}).equals(df)


# validate_subject_id: same as pandas.
@pytest.mark.parametrize("column", ["integer", "text", "float", "boolean"])
def test_validate_subject_id_requires_integers(column):
    df = as_polars(edge_case_table(column)).rename({column: "subject_id"})
    if column == "integer":
        utils.validate_subject_id(df)
    else:
        with pytest.raises(ValueError, match="integer"):
            utils.validate_subject_id(df)
    with pytest.raises(ValueError, match="Missing"):
        utils.validate_subject_id(pl.DataFrame({"a": [1]}))


# remove_timezones: local Danish time, not UTC.
def test_remove_timezones_converts_to_local_time():
    out = utils.remove_timezones(as_polars(edge_case_table("datetime_tz", "text")))
    assert out.schema["datetime_tz"] == pl.Datetime("us")
    assert out["datetime_tz"][:2].to_list() == [dt.datetime(2020, 1, 6, 0, 30), None]  # 23:30 UTC is 00:30 in Copenhagen
    assert out["text"].equals(as_polars(edge_case_table("text"))["text"])


def test_map_pids_to_ints_rejects_float_ids():
    with pytest.raises(ValueError, match="store them as text or integers"):
        utils.map_pids_to_ints(pl.DataFrame({"subject_id": [101.0, None]}), {"101": 0})


def test_normalize_integer_columns_nulls_numbers_that_are_not_int64(caplog):
    df = pl.DataFrame({"c": ["5", "1e5", "nan", "inf", "1e20"], "f": [5.0, 1e5, float("nan"), float("inf"), 1e20]})
    with caplog.at_level(logging.WARNING):
        out = utils.normalize_integer_columns(df, ["c", "f"])
    assert out["c"].to_list() == out["f"].to_list() == [5, 100_000, None, None, None]  # 1e20 is beyond Int64
    assert "3 values in 'c' are not integers" in caplog.text
