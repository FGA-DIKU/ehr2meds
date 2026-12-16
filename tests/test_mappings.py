"""preMEDS mappings: compared with the pandas version where it behaves as intended, else tested against the spec."""

import datetime as dt
import logging
import polars as pl
import pytest
from ehr2meds.preMEDS.mappings import add_sor_attributes, apply_mapping
from tests.legacy_pandas import mappings as legacy
from tests.parity import assert_same

D = dt.datetime


def mapped(df: pl.DataFrame, map_table: pl.DataFrame, **kwargs) -> pl.DataFrame:
    return apply_mapping(df, map_table, join_col="k", source_col="id", target_columns={"v": None}, **kwargs)


# apply_mapping: same as pandas when both sides have the same type and keys are unique.
@pytest.mark.parametrize("how", ["inner", "left"])
@pytest.mark.parametrize(
    "ids, keys",
    [([3, 1, 2, 1, 9], [1, 2, 3]), (["C", "A", "B", "A", "Z", None], ["A", "B", "C"])],
    ids=["integer", "text"],
)
def test_apply_mapping_matches_pandas_on_same_key_types(ids, keys, how):
    df = pl.DataFrame({"id": ids, "row_idx": range(len(ids))})
    map_table = pl.DataFrame({"k": keys, "v": ["a", "b", "c"], "w": ["x", "y", "z"]})
    config = dict(join_col="k", source_col="id", target_columns={"v": "out", "w": None}, how=how)
    expected = legacy.apply_mapping(df.to_pandas(), map_table.to_pandas(), **config)
    assert_same(expected, apply_mapping(df, map_table, **config))


def test_numeric_keys_match_integer_like_text_and_leave_the_source_untouched():
    df = pl.DataFrame({"id": ["05", " 5 ", "5.0", "x", "5.5", None]})
    out = mapped(df, pl.DataFrame({"k": [5], "v": ["a"]}), how="left")
    assert out["id"].to_list() == df["id"].to_list()
    assert out["v"].to_list() == ["a", "a", "a", None, None, None]


@pytest.mark.parametrize("ids", [[5, 7], [5.0, 7.0]], ids=["integer", "float"])
def test_numeric_source_matches_integer_like_text_keys(ids):
    out = mapped(pl.DataFrame({"id": ids}), pl.DataFrame({"k": ["05", "7"], "v": ["a", "b"]}))
    assert out["v"].to_list() == ["a", "b"]


def test_large_text_ids_match_only_their_own_key():
    big = 2**53  # Float64 can't tell 2**53 and 2**53 + 1 apart
    df = pl.DataFrame({"id": [str(big), str(big + 1), f"{big}.0"]})
    out = mapped(df, pl.DataFrame({"k": [big], "v": ["a"]}), how="left")
    assert out["v"].to_list() == ["a", None, "a"]


def test_text_keys_match_exactly_and_placeholders_never_match():
    df = pl.DataFrame({"id": ["A1", " A1", "a1", "", ".", None]})
    out = mapped(df, pl.DataFrame({"k": ["A1", "", ".", None], "v": ["a", "e", "d", "n"]}), how="left")
    assert out["v"].to_list() == ["a", None, None, None, None, None]


def test_duplicate_keys_collapse_when_identical_and_raise_when_different():
    df = pl.DataFrame({"id": [1, 2]})
    assert mapped(df, pl.DataFrame({"k": [1, 1, 2], "v": ["a", "a", "b"]}))["v"].to_list() == ["a", "b"]
    with pytest.raises(ValueError, match=r"different values .* \[1\]"):
        mapped(df, pl.DataFrame({"k": [1, 1, 2], "v": ["a", "c", "b"]}))


def test_unmatched_rows_are_logged_and_dropped_only_for_inner(caplog):
    df = pl.DataFrame({"id": [1, 2, 2, None]})
    map_table = pl.DataFrame({"k": [1], "v": ["a"]})
    with caplog.at_level(logging.WARNING):
        assert mapped(df, map_table)["id"].to_list() == [1]
    assert "3 rows with 2 values of 'id' have no match" in caplog.text
    assert mapped(df, map_table, how="left")["v"].to_list() == ["a", None, None, None]


def test_existing_columns_are_never_overwritten_except_a_dropped_source():
    map_table = pl.DataFrame({"k": [1], "v": ["a"]})
    with pytest.raises(ValueError, match="overwrite"):
        mapped(pl.DataFrame({"id": [1], "v": ["old"]}), map_table)
    out = apply_mapping(
        pl.DataFrame({"id": [1]}), map_table, join_col="k", source_col="id", target_columns={"v": "id"}, drop_source=True
    )
    assert out.to_dict(as_series=False) == {"id": ["a"]}


def test_only_inner_and_left_joins():
    with pytest.raises(ValueError, match="how"):
        mapped(pl.DataFrame({"id": [1]}), pl.DataFrame({"k": [1], "v": ["a"]}), how="outer")


# add_sor_attributes
SOR = pl.DataFrame(
    {
        "sor_id": ["100", "100", "100", "200"],
        "valid_from": [D(2010, 1, 1), D(2015, 1, 1), D(2020, 1, 1), D(2010, 1, 1)],
        "valid_to": [D(2014, 12, 31), D(2019, 12, 31), None, D(2012, 1, 1)],
        "region": [None, "1084", "1085", "1081"],
        "primary_specialty": ["A", "B", "C", "D"],
    }
)
SOR_CONFIG = {"source_column": "sor", "source_date_column": "date", "join_on": "sor_id"}


def test_sor_matches_pandas_on_clean_input():
    df = pl.DataFrame(
        {
            "sor": ["100", "100", "100", "200", "300", None],
            "date": ["2012-06-01", "2016-01-01", "2024-01-01", "2013-01-01", "2016-01-01", "2016-01-01"],
        }
    )
    expected = legacy.add_sor_attributes(df.to_pandas(), SOR.to_pandas(), SOR_CONFIG)
    assert_same(expected, add_sor_attributes(df, SOR, SOR_CONFIG))


def test_sor_cleans_ids_and_reads_dates_day_first(caplog):
    df = pl.DataFrame(
        {"sor": [' ="100" ', "100.0", ".", "200"], "date": ["01/02/2016", "2016-02-01", "2016-02-01", "garbage"]}
    )
    with caplog.at_level(logging.WARNING):
        out = add_sor_attributes(df, SOR, SOR_CONFIG)
    assert out["region"].to_list() == ["1084", "1084", None, None]
    assert out["specialty"].to_list() == ["B", "B", None, None]
    assert "1 SOR units and dates in 'sor' have no valid SOR period" in caplog.text


def test_sor_open_ended_period_needs_a_readable_date():
    sor = SOR.head(1).with_columns(
        pl.lit(None, pl.Datetime("us")).alias("valid_from"), pl.lit(None, pl.Datetime("us")).alias("valid_to")
    )
    df = pl.DataFrame({"sor": ["100", "100"], "date": ["2016-01-01", "garbage"]})
    assert add_sor_attributes(df, sor, SOR_CONFIG)["specialty"].to_list() == ["A", None]


def test_sor_refuses_to_overwrite_region():
    with pytest.raises(ValueError, match="region"):
        add_sor_attributes(pl.DataFrame({"sor": ["100"], "date": ["2016-01-01"], "region": ["x"]}), SOR, SOR_CONFIG)
