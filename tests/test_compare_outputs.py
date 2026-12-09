import datetime as dt
import pyarrow as pa
import pyarrow.parquet as pq
from tests.compare_outputs import compare_dirs

TABLE = pa.table(
    {
        "subject_id": pa.array([1, 2, 3], pa.int64()),
        "code": ["A", None, "C"],
        "time": pa.array([dt.time(12, 34, 56), dt.time(8), None], pa.time32("s")),
    }
)


def write(directory, table, csv=None):
    directory.mkdir()
    pq.write_table(table, directory / "t.parquet")
    (directory / "u.csv").write_text(csv if csv is not None else "a,b\n1,x\n2,y\n")
    return directory


def test_same_output_in_another_row_order_has_no_differences(tmp_path):
    expected = write(tmp_path / "a", TABLE)
    actual = write(tmp_path / "b", TABLE.take([2, 0, 1]), "a,b\n2,y\n1,x\n")
    assert compare_dirs(expected, actual) == {}


def test_differences_are_reported_per_column(tmp_path):
    expected = write(tmp_path / "a", TABLE)
    changed = pa.table(
        {
            "subject_id": pa.array([1.0, 2.0, 3.0]),
            "code": ["X", "X", "X"],
            "time": pa.array([dt.time(8)] * 3, pa.time32("s")),
        }
    )
    actual = write(tmp_path / "b", changed, "a,b\n1,x\n")
    (actual / "extra.parquet").write_bytes((actual / "t.parquet").read_bytes())
    assert compare_dirs(expected, actual) == {
        "extra.parquet": [f"only in {actual}"],
        "t.parquet": [
            "column 'code' nulls: 1 vs 0",
            "column 'code' values differ",
            "column 'subject_id' type: Int64 vs Float64",
            "column 'time' nulls: 1 vs 0",
            "column 'time' values differ",
        ],
        "u.csv": ["column 'a' values differ", "column 'b' values differ", "rows: 2 vs 1"],
    }


def test_values_paired_with_other_rows_are_reported(tmp_path):
    expected = write(tmp_path / "a", TABLE)
    swapped = TABLE.set_column(1, "code", pa.array(["C", None, "A"]))  # each column keeps its values
    assert compare_dirs(expected, write(tmp_path / "b", swapped)) == {
        "t.parquet": ["rows differ: values are paired differently"]
    }
