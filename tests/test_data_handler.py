"""preMEDS data_handler: compared with the pandas version where it behaves as intended, else tested against the spec."""

import datetime as dt
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from ehr2meds.preMEDS.data_handler import DataHandler
from tests.legacy_pandas.data_handler import DataHandler as LegacyDataHandler
from tests.parity import assert_same


def test_parquet_load_matches_pandas_without_nulls(tmp_path):
    path = str(tmp_path / "t.parquet")
    pq.write_table(pa.table({"a": [1, 2], "b": ["x", "y"], "c": [1.5, 2.5]}), path)
    cols = {"a": "renamed", "b": None}
    assert_same(LegacyDataHandler().load(path, cols), DataHandler().load(path, cols))


def test_csv_is_read_as_text_and_only_empty_fields_are_null(tmp_path):
    path = tmp_path / "t.csv"
    path.write_bytes("﻿id,code,unused\n0123,NA,1\n0456,NULL,2\n,N/A,3\n0099, . ,4\n".encode())  # with a byte-order mark
    out = DataHandler().load(str(path), {"id": "subject_id", "code": None})
    assert out.to_dict(as_series=False) == {"subject_id": ["0123", "0456", None, "0099"], "code": ["NA", "NULL", "N/A", " . "]}


def test_missing_csv_column_names_the_column(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("id\n1\n")
    with pytest.raises(KeyError, match="nope"):
        DataHandler().load(str(path), {"nope": None})


def test_csv_chunks_have_the_same_types_and_at_least_chunksize_rows(tmp_path):
    path = tmp_path / "t.csv"
    rows = 200_000
    path.write_text("id,value\n" + "".join(f"{i},{'x' if i == rows - 1 else i}\n" for i in range(rows)))
    chunks = list(DataHandler(chunksize=50_000).load_chunks(str(path), {"id": None, "value": None}))
    assert sum(chunk.height for chunk in chunks) == rows
    assert all(chunk.height >= 50_000 for chunk in chunks[:-1]) and len(chunks) > 1
    assert {chunk.schema["value"] for chunk in chunks} == {pl.String}


def test_parquet_chunks_keep_integer_types_when_only_some_have_nulls(tmp_path):
    path = str(tmp_path / "t.parquet")
    pq.write_table(pa.table({"n": pa.array([1, 2, None, 4], pa.int64())}), path)
    chunks = list(DataHandler(chunksize=2).load_chunks(path, {"n": None}))
    assert [chunk["n"].to_list() for chunk in chunks] == [[1, 2], [None, 4]]
    assert {chunk.schema["n"] for chunk in chunks} == {pl.Int64}


def test_parquet_save_casts_all_null_chunks_and_rejects_other_mismatches(tmp_path):
    handler = DataHandler(output_dir=str(tmp_path))
    handler.save(pl.DataFrame({"a": ["x"], "b": [1]}), "t")
    handler.save(pl.DataFrame({"a": [None], "b": [2]}), "t")  # "a" is Null-typed in this chunk
    with pytest.raises(ValueError, match="b: int64"):
        handler.save(pl.DataFrame({"a": ["y"], "b": ["not a number"]}), "t")
    handler.close()
    assert pl.read_parquet(tmp_path / "t.parquet").to_dict(as_series=False) == {"a": ["x", None], "b": [1, 2]}


def test_csv_save_writes_one_header_and_replaces_files_from_earlier_runs(tmp_path):
    (tmp_path / "t.csv").write_text("old run\n")
    handler = DataHandler(output_dir=str(tmp_path), write_file_type="csv")
    handler.save(pl.DataFrame({"ts": [dt.datetime(2020, 1, 5, 8)], "n": [1]}), "t")
    handler.save(pl.DataFrame({"ts": [dt.datetime(2020, 1, 5, 8, 0, 0, 500000)], "n": [2]}), "t")
    handler.save(pl.DataFrame({"ts": [], "n": []}), "t")  # empty chunks are skipped
    handler.close()
    assert (tmp_path / "t.csv").read_text() == "ts,n\n2020-01-05 08:00:00,1\n2020-01-05 08:00:00.500,2\n"


def test_unsupported_file_types(tmp_path):
    with pytest.raises(ValueError, match="Unsupported"):
        DataHandler().load(str(tmp_path / "t.xlsx"), {"a": None})
    with pytest.raises(ValueError, match="Unsupported"):
        next(DataHandler().load_chunks(str(tmp_path / "t.xlsx"), {"a": None}))


def test_csv_values_may_span_lines_across_reader_blocks(tmp_path):
    path = tmp_path / "t.csv"
    rows = 40_000  # over pyarrow's 1 MiB block, so some value spans a block boundary
    path.write_text("id,text\n" + "".join(f'{i},"first line\nsecond line"\n' for i in range(rows)))
    handler = DataHandler(chunksize=rows)
    cols = {"id": None, "text": None}
    for df in (handler.load(str(path), cols), pl.concat(handler.load_chunks(str(path), cols))):
        assert df.height == rows and df["text"].unique().to_list() == ["first line\nsecond line"]


def test_parquet_categorical_becomes_text_and_timezones_become_local_time(tmp_path):
    path = tmp_path / "t.parquet"
    utc = pa.array([dt.datetime(2020, 1, 5, 23, 30)], pa.timestamp("us", tz="UTC"))
    pq.write_table(pa.table({"c": pa.array(["A"]).dictionary_encode(), "t": utc}), path)
    for df in (
        DataHandler().load(str(path), {"c": None, "t": None}),
        *DataHandler().load_chunks(str(path), {"c": None, "t": None}),
    ):
        assert df.schema == {"c": pl.String, "t": pl.Datetime("us")}
        assert df.row(0) == ("A", dt.datetime(2020, 1, 6, 0, 30))  # Copenhagen time


def test_a_column_without_values_in_the_whole_file_is_an_error(tmp_path):
    path = tmp_path / "t.parquet"
    pq.write_table(pa.table({"a": [1], "empty": pa.nulls(1)}), path)
    with pytest.raises(ValueError, match=r"\['gone'\] have no values"):
        DataHandler().load(str(path), {"a": None, "empty": "gone"})
