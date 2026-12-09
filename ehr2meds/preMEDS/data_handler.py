import logging
import os
import polars as pl
import polars.selectors as cs
import pyarrow as pa
import pyarrow.csv as pv
import pyarrow.parquet as pq
from ehr2meds.preMEDS.utils import remove_timezones
from typing import Iterator, Mapping, Optional

logger = logging.getLogger(__name__)


class DataHandler:
    """Handles data loading and saving operations.

    CSV columns are read as text, so values such as "0123" and "NA" are kept as written; only empty fields are null.
    Quoted CSV values may span lines.
    Parquet columns keep their stored types. Both are read through pyarrow, so every chunk of a file has the same types.

    Args:
        output_dir: Directory path for output files
        write_file_type: Type of files to write (e.g. 'csv', 'parquet')
        chunksize: Number of rows per chunk when reading large files
    """

    def __init__(
        self,
        output_dir: Optional[str] = None,
        write_file_type: str = "parquet",
        chunksize: int = 1_000_000,
    ):
        self.output_dir = output_dir
        self.write_file_type = write_file_type
        self.chunksize = chunksize
        self.writers = {}

    def load(self, filename: str, cols: Mapping[str, Optional[str]]) -> pl.DataFrame:
        if filename.endswith(".parquet"):
            table = pq.read_table(filename, columns=list(cols))
        elif filename.endswith((".csv", ".asc")):
            table = pv.read_csv(
                filename, parse_options=pv.ParseOptions(newlines_in_values=True), convert_options=csv_options(cols)
            )
        else:
            raise ValueError(f"Unsupported file type: {filename}")
        return renamed(table, cols)

    def load_chunks(self, filename: str, cols: Mapping[str, Optional[str]]) -> Iterator[pl.DataFrame]:
        if filename.endswith(".parquet"):
            for batch in pq.ParquetFile(filename).iter_batches(columns=list(cols), batch_size=self.chunksize):
                yield renamed(batch, cols)
        elif filename.endswith((".csv", ".asc")):
            # The CSV reader yields blocks of bytes; collect them into chunks of at least chunksize rows.
            pending, rows = [], 0
            for batch in pv.open_csv(
                filename, parse_options=pv.ParseOptions(newlines_in_values=True), convert_options=csv_options(cols)
            ):
                pending.append(batch)
                rows += batch.num_rows
                if rows >= self.chunksize:
                    yield renamed(pa.Table.from_batches(pending), cols)
                    pending, rows = [], 0
            if rows:
                yield renamed(pa.Table.from_batches(pending), cols)
        else:
            raise ValueError(f"Unsupported file type: {filename}")

    def save(self, df: pl.DataFrame, filename: str) -> None:
        """Append a chunk to the output file; the first chunk of each file in this run replaces any old file."""
        if df.is_empty():
            logger.warning(f"Empty DataFrame for {filename}, skipping save")
            return

        if self.output_dir is None:
            raise AttributeError("output_dir is not set")

        logger.info(f"Saving {filename} with {len(df):_} rows")
        os.makedirs(self.output_dir, exist_ok=True)
        path = self.path(filename)
        first = filename not in self.writers

        if self.write_file_type == "parquet":
            table = df.to_arrow()
            if first:
                self.writers[filename] = pq.ParquetWriter(path, table.schema, compression="snappy")
            self.writers[filename].write_table(matching_schema(table, self.writers[filename].schema, filename))
        elif self.write_file_type == "csv":
            if first:
                self.writers[filename] = open(path, "wb")  # polars writes UTF-8 bytes, whatever the platform encoding
            df.write_csv(self.writers[filename], include_header=first, datetime_format="%Y-%m-%d %H:%M:%S%.f")
        else:
            raise ValueError(f"Filetype {self.write_file_type} not implemented.")

    def path(self, filename: str) -> str:
        """Where ``save`` writes the output file of this name."""
        return os.path.join(self.output_dir, f"{filename}.{self.write_file_type}")

    def close(self):
        """Close all open output files."""
        for writer in self.writers.values():
            writer.close()
        self.writers.clear()


def csv_options(cols: Mapping[str, Optional[str]]) -> pv.ConvertOptions:
    """Read only the configured columns, all as text; only empty fields are null."""
    return pv.ConvertOptions(
        include_columns=list(cols),
        column_types={column: pa.string() for column in cols},
        null_values=[""],
        strings_can_be_null=True,
    )


def renamed(data: pa.Table | pa.RecordBatch, cols: Mapping[str, Optional[str]]) -> pl.DataFrame:
    """Rename the columns; categorical columns become text, and datetimes local time without a timezone."""
    df = pl.from_arrow(data).rename({source: target for source, target in cols.items() if target is not None})
    # A Parquet column gets this type only when it has no value in the whole file.
    empty = [column for column, dtype in df.schema.items() if dtype == pl.Null]
    if empty:
        raise ValueError(f"Columns {empty} have no values in the whole file; remove them from the config")
    return remove_timezones(df.with_columns(cs.by_dtype(pl.Categorical, pl.Enum).cast(pl.String)))


def matching_schema(table: pa.Table, schema: pa.Schema, filename: str) -> pa.Table:
    """Cast a chunk to the schema of the file's first chunk, e.g. a column that is all null in this chunk."""
    try:
        return table.cast(schema)
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError, ValueError) as error:
        differing = [
            f"{old.name}: {old.type} -> {new.name}: {new.type}" for old, new in zip(schema, table.schema) if old != new
        ]
        raise ValueError(f"A chunk of {filename!r} does not match the earlier chunks: {differing}") from error
