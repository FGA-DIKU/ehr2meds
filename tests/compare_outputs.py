"""Compare two preMEDS output folders, e.g. a run on main against the same config on the polars branch.

    python -m tests.compare_outputs <main_output_dir> <polars_output_dir>

Tables are streamed, so billion-row outputs fit in memory. Per table it compares the row count, the column
names and types, each column's null count, and order-independent fingerprints of each column's values and of whole
rows, so values that moved to another row (e.g. a code on the wrong patient) are caught too.
Row order is not compared. Delete together with tests/legacy_pandas once the port is merged.
"""

import polars as pl
import pyarrow.dataset as ds
import sys
from pathlib import Path


def scan(path: Path) -> pl.LazyFrame:
    if path.suffix == ".parquet":
        # Through pyarrow: polars' own parquet reader misreads time32 columns.
        return pl.scan_pyarrow_dataset(ds.dataset(path))
    return pl.scan_csv(path, infer_schema=False)


def profile(path: Path) -> tuple[pl.Schema, dict]:
    lf = scan(path)
    schema = lf.collect_schema()
    stats = lf.select(
        pl.len().alias("rows"),
        *(pl.col(c).null_count().alias(f"nulls {c}") for c in schema),
        *(pl.col(c).hash(seed=0).sum().alias(f"values {c}") for c in schema),
        pl.struct(sorted(schema)).hash(seed=0).sum().alias("row values"),
    )
    return schema, stats.collect().row(0, named=True)


def compare_tables(expected: Path, actual: Path) -> list[str]:
    (expected_schema, expected_stats), (actual_schema, actual_stats) = profile(expected), profile(actual)
    problems = []
    if expected_stats["rows"] != actual_stats["rows"]:
        problems.append(f"rows: {expected_stats['rows']:_} vs {actual_stats['rows']:_}")
    for column in expected_schema.keys() - actual_schema.keys():
        problems.append(f"column {column!r} missing")
    for column in actual_schema.keys() - expected_schema.keys():
        problems.append(f"column {column!r} added")
    for column in expected_schema.keys() & actual_schema.keys():
        if expected_schema[column] != actual_schema[column]:
            # Fingerprints of different types never match, so only the type is reported.
            problems.append(f"column {column!r} type: {expected_schema[column]} vs {actual_schema[column]}")
            continue
        for stat in ("nulls", "values"):
            key = f"{stat} {column}"
            if expected_stats[key] != actual_stats[key]:
                detail = f": {expected_stats[key]:_} vs {actual_stats[key]:_}" if stat == "nulls" else " differ"
                problems.append(f"column {column!r} {stat}{detail}")
    # Only meaningful when every column matched on its own: then a difference means values were paired differently.
    if not problems and expected_stats["row values"] != actual_stats["row values"]:
        problems.append("rows differ: values are paired differently")
    return sorted(problems)


def compare_dirs(expected: Path, actual: Path) -> dict[str, list[str]]:
    """Problems per output file; files without problems are left out."""
    names = {p.name for d in (expected, actual) for p in d.iterdir() if p.suffix in (".parquet", ".csv")}
    report = {}
    for name in sorted(names):
        if not (expected / name).exists() or not (actual / name).exists():
            report[name] = [f"only in {expected if (expected / name).exists() else actual}"]
        elif problems := compare_tables(expected / name, actual / name):
            report[name] = problems
    return report


if __name__ == "__main__":
    report = compare_dirs(Path(sys.argv[1]), Path(sys.argv[2]))
    for name, problems in report.items():
        print(f"{name}\n" + "\n".join(f"  {p}" for p in problems))
    print("No differences." if not report else f"{len(report)} file(s) differ.")
    sys.exit(bool(report))
