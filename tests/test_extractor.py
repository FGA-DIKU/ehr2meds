"""preMEDS extractor and data-quality summary, tested against the spec."""

import logging
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from ehr2meds.preMEDS.data_quality import get_data_quality_summary
from ehr2meds.preMEDS.extractor import PREMEDSExtractor
from omegaconf import OmegaConf


def extractor(tmp_path, tables=None, subject_id_mapping=None):
    cfg = {
        "paths": {"output": str(tmp_path / "out")},
        "write_file_type": "parquet",
        "chunksize": 2,
        "test": False,
        "num_workers": 2,
        "subject_id_mapping": subject_id_mapping,
        "tables": tables if tables is not None else {},
    }
    return PREMEDSExtractor(OmegaConf.create(cfg))


def population(tmp_path, columns) -> dict:
    pq.write_table(pa.table(columns), tmp_path / "pop.parquet")
    return {"file": str(tmp_path / "pop.parquet"), "subject_id_col": "id", "mapping_id_col": None}


def test_subject_ids_are_exact_text_in_sorted_order(tmp_path):
    config = population(tmp_path, {"id": pa.array([101, None, 9, 101], pa.int64())})  # pandas made these "101.0"
    mapping = extractor(tmp_path, subject_id_mapping=config).get_subject_id_mapping()
    assert mapping == {"101": 0, "9": 1}
    assert pl.read_parquet(tmp_path / "out" / "subject_id_mapping.parquet")["id"].to_list() == ["101", "9"]


def test_placeholder_subject_ids_get_no_integer(tmp_path):
    config = population(tmp_path, {"id": ["B", ".", "A", ""]})
    assert extractor(tmp_path, subject_id_mapping=config).get_subject_id_mapping() == {"A": 0, "B": 1}


def test_text_mapping_values_are_read_as_integers(tmp_path):
    # As a CSV population file gives them; "17.0" is how pandas writes an integer column with gaps.
    config = population(tmp_path, {"id": ["A", "B", "C", "C"], "m": [" 17", "18.0", "19", "19.0"]}) | {"mapping_id_col": "m"}
    assert extractor(tmp_path, subject_id_mapping=config).get_subject_id_mapping() == {"A": 17, "B": 18, "C": 19}


@pytest.mark.parametrize("value", ["x", "1.5", None])
def test_mapping_values_that_are_not_integers_are_an_error(tmp_path, value):
    config = population(tmp_path, {"id": ["A", "B"], "m": ["1", value]}) | {"mapping_id_col": "m"}
    with pytest.raises(ValueError, match=r"'m' values that are missing or not integers, for subject IDs \['B'\]"):
        extractor(tmp_path, subject_id_mapping=config).get_subject_id_mapping()


def test_subject_ids_sharing_a_mapping_value_are_an_error(tmp_path):
    # "9007199254740993.0" rounds to 2**53 through Float64, so it collides with B.
    values = ["5", "9007199254740992", "9007199254740993.0", "5.0"]
    config = population(tmp_path, {"id": ["A", "B", "C", "D"], "m": values}) | {"mapping_id_col": "m"}
    with pytest.raises(ValueError, match=r"'m' values shared by more than one subject ID, e\.g\. \[5, 9007199254740992\]"):
        extractor(tmp_path, subject_id_mapping=config).get_subject_id_mapping()


def test_subject_id_with_two_mapping_values_is_an_error(tmp_path):
    config = population(tmp_path, {"id": ["A", "A", "B", "B"], "m": [1, 2, 3, 3]}) | {"mapping_id_col": "m"}
    with pytest.raises(ValueError, match=r"more than one 'm' value, e\.g\. \['A'\]"):
        extractor(tmp_path, subject_id_mapping=config).get_subject_id_mapping()


def test_null_counts_are_summed_over_chunks():
    row_result = {"input": 2, "output": 2, "stages": {}}
    worker = [["t.csv", row_result, {"a": 1, "b": 0}, 2], ["t.csv", row_result, {"a": 2, "b": 0}, 3]]
    assert dict(get_data_quality_summary([worker])["nulls"]) == {("t.csv", "a"): [3, 5], ("t.csv", "b"): [0, 5]}


def test_a_failing_table_does_not_stop_the_others_and_leaves_no_output(tmp_path, caplog):
    (tmp_path / "good.csv").write_text("subject_id,d,t\n1,2020-01-05,25:00\n2,2020-01-06,08:00\n3,2020-01-07,09:00\n")
    (tmp_path / "bad.csv").write_text("subject_id\nX\n")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "bad.parquet").write_text("output of an earlier run")
    good = {"filename": str(tmp_path / "good.csv"), "columns": {"subject_id": None, "d": None, "t": None}}
    good |= {"normalize_integer_columns": ["subject_id"], "timestamp_columns": {"ts": {"date": "d", "time": "t"}}}
    bad = {"filename": str(tmp_path / "bad.csv"), "columns": {"subject_id": None}}  # text subject IDs fail validation
    with caplog.at_level(logging.INFO), pytest.raises(RuntimeError, match=r"1 tables failed.*bad: ValueError"):
        extractor(tmp_path, tables={"good": good, "bad": bad}).process_tables()
    assert pl.read_parquet(tmp_path / "out" / "good.parquet").height == 3
    assert not (tmp_path / "out" / "bad.parquet").exists()
    assert "1 values in 't' are not valid times" in caplog.text  # logged in a worker, received here


def test_float_subject_ids_are_an_error(tmp_path):
    config = population(tmp_path, {"id": pa.array([101.0, None], pa.float64())})  # e.g. written by pandas
    with pytest.raises(ValueError, match="'id' are stored as Float64"):
        extractor(tmp_path, subject_id_mapping=config).get_subject_id_mapping()
