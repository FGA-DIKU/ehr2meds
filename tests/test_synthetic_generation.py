"""Synthetic raw data generator: linked columns, hidden columns, CSV output and the date generators."""

import inspect
import polars as pl
import random
from datetime import date, datetime, time
from ehr2meds import generate_synthetic_raw_data as synth
from ehr2meds.synthetic_data_generation import corrupt, generate
from omegaconf import OmegaConf


def generate_from(cfg, output_dir):
    generators_dict = {name: obj for name, obj in inspect.getmembers(generate) if inspect.isfunction(obj)}
    corruptors_dict = {name: obj for name, obj in inspect.getmembers(corrupt) if inspect.isfunction(obj)}
    random.seed(0)
    synth.generate_tables(OmegaConf.create(cfg), output_dir, generators_dict, corruptors_dict)


def test_linked_columns_from_one_file_share_a_row_and_hidden_columns_are_not_saved(tmp_path):
    births = {
        "N": 20,
        "columns": {
            "mother": {"type": "person_id"},
            "pregnancy_start": {"type": "rand_date", "args": {"start": 2000, "end": 2010, "format": "%Y-%m-%d"}},
            "birth": {
                "type": "date_offset",
                "match": {"anchor": "pregnancy_start"},
                "args": {"min_days": 250, "max_days": 290},
            },
        },
    }
    visits = {
        "N": 100,
        "linked_columns": {
            "mother": {"type": "choice", "file": "births", "linked_on": "mother"},
            "pregnancy_start": {"type": "choice", "file": "births", "linked_on": "pregnancy_start", "hidden": True},
            "birth": {"type": "choice", "file": "births", "linked_on": "birth", "hidden": True},
        },
        "columns": {"visit": {"type": "date_between", "match": {"start": "pregnancy_start", "end": "birth"}}},
    }
    generate_from({"data": {"births": births}, "linked_data": {"visits": visits}}, tmp_path)

    saved = pl.read_csv(tmp_path / "visits.csv", try_parse_dates=True)
    assert saved.columns == ["mother", "visit"]
    joined = saved.join(pl.read_csv(tmp_path / "births.csv", try_parse_dates=True), on="mother", how="left")
    assert joined["birth"].null_count() == 0
    assert joined.filter((pl.col("visit") < pl.col("pregnancy_start")) | (pl.col("visit") > pl.col("birth"))).height == 0


def test_corruptions_apply_to_linked_columns(tmp_path):
    people = {"N": 5, "columns": {"cpr": {"type": "person_id"}}}
    linked_cpr = {
        "type": "choice",
        "file": "people",
        "linked_on": "cpr",
        "corruptions": [{"type": "truncation", "args": {"max_length": 10, "probability": 1.0}}],
    }
    records = {"N": 5, "linked_columns": {"cpr": linked_cpr}, "columns": {"value": {"type": "rand_int"}}}
    generate_from({"data": {"people": people}, "linked_data": {"records": records}}, tmp_path)

    assert pl.read_csv(tmp_path / "records.csv")["cpr"].str.len_chars().to_list() == [10] * 5


def test_mixed_type_columns_become_text():
    df = synth.rows_to_df([{"t": time(12, 30), "n": 1}, {"t": ".", "n": None}])
    assert df.schema == pl.Schema({"t": pl.String, "n": pl.Int64})
    assert df["t"].to_list() == ["12:30:00", "."]


def test_csv_writes_dates_and_times_as_text_and_empty_strings_as_empty_fields(tmp_path):
    df = pl.DataFrame(
        {
            "d": [date(2020, 1, 2)],
            "dt": [datetime(2020, 1, 2, 3, 4, 5)],
            "t": [time(12, 30)],
            "s": [""],
        }
    )
    synth.save_df(df, tmp_path, "table", ext="csv", saving_cfg={})
    assert (tmp_path / "table.csv").read_text() == "d,dt,t,s\n2020-01-02,2020-01-02 03:04:05,12:30:00,\n"


def test_date_generators():
    assert generate.days_before("2020-03-01", 1) == "2020-02-29"
    assert generate.date_offset("2020-03-01", 2, 2) == "2020-03-03"
    assert generate.date_between(None, "2020-03-01") is None
    assert "2020-01-01" <= generate.date_between("2020-01-01", "2020-01-31") <= "2020-01-31"


def test_age_at_counts_whole_years():
    assert generate.age_at("1990-06-15", "2020-06-14") == 29
    assert generate.age_at("1990-06-15", "2020-06-15") == 30
    assert generate.age_at(None, "2020-06-15") is None


def test_gestationsalder_with_fraction():
    assert generate.gestationsalder_with_fraction(266) == "38"
    assert generate.gestationsalder_with_fraction(268) == "38 2/7"
