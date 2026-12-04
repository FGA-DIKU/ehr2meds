import logging
import logging.handlers
import multiprocessing
import os
import polars as pl
from ehr2meds.preMEDS.data_handler import DataHandler
from ehr2meds.preMEDS.data_quality import (
    format_data_quality_summary,
    get_data_quality_summary,
)
from ehr2meds.preMEDS.processors import Processor
from ehr2meds.preMEDS.utils import as_integer, subject_id_text
from tqdm import tqdm
from typing import Dict, Optional, Union

logger = logging.getLogger(__name__)


def process_single_table_worker(args):
    """Process one table in a worker process.

    Returns one [filename, row changes, null counts per column, rows] entry per chunk, or the error as text if the
    table failed; its output file is then deleted, so no partial table is left behind.
    """
    table_name, table_config, output_path, write_file_type, chunksize, test, subject_id_mapping = args
    logger.info(f"Starting process for table: {table_name}")
    data_handler = DataHandler(output_dir=output_path, write_file_type=write_file_type, chunksize=chunksize)

    try:
        summary = []
        next_row_idx = 0
        for chunk in tqdm(
            data_handler.load_chunks(table_config["filename"], cols=table_config["columns"]),
            desc=f"Chunks {table_name}",
            position=0,
            leave=True,
        ):
            processed_chunk, row_result = Processor.process(
                chunk,
                table_config,
                data_handler,
                subject_id_mapping,
                row_index_start=next_row_idx,
            )
            next_row_idx += chunk.height
            data_handler.save(processed_chunk, table_name)
            nulls = processed_chunk.null_count().row(0, named=True)
            summary.append([table_config["filename"], row_result, nulls, processed_chunk.height])
            if test:
                break

        logger.info(f"Finished processing table: {table_name}. Save path {output_path}/{table_name}")
        return summary

    except Exception as error:
        logger.exception(f"Error processing {table_name}")
        data_handler.close()
        path = data_handler.path(table_name)
        if os.path.exists(path):
            os.remove(path)
        return f"{type(error).__name__}: {error}"

    finally:
        data_handler.close()


def log_to_queue(queue, level: int) -> None:
    """Send this worker's log records to the main process, which writes them to its own handlers."""
    root = logging.getLogger()
    root.handlers = [logging.handlers.QueueHandler(queue)]
    root.setLevel(level)


class PREMEDSExtractor:
    """
    Preprocessor for MEDS (Medical Event Data Set) that handles patient data and medical tables.

    This class processes medical data by:
    1. Building subject ID mappings
    2. Processing various medical tables (diagnoses, procedures, etc.)
    3. Formatting and cleaning the data according to specified configurations
    """

    def __init__(self, cfg):
        self.cfg = cfg

        # Create data handler for tables
        self.data_handler = DataHandler(
            output_dir=cfg.paths.output,
            write_file_type=cfg.write_file_type,
            chunksize=cfg.chunksize,
        )

    def __call__(self):
        subject_id_mapping = self.get_subject_id_mapping()
        self.process_tables(subject_id_mapping)

    def get_subject_id_mapping(self) -> Union[None, Dict[str, int]]:
        """Map each patient ID, as exact text, to an integer: the mapping column, else its rank in sorted order."""
        if not self.cfg.get("subject_id_mapping"):
            return None
        logger.info("Loading dataframe for subject ID mapping")
        id_col = self.cfg.subject_id_mapping.subject_id_col
        map_col = self.cfg.subject_id_mapping.mapping_id_col
        cols = {id_col: None} | ({map_col: None} if map_col is not None else {})

        df = self.data_handler.load(self.cfg.subject_id_mapping.file, cols=cols)
        df = df.with_columns(subject_id_text(df, id_col)).drop_nulls(id_col)
        if map_col:
            # Read as integers, so " 17" and "17.0" from a CSV file match; anything else would lose the patient.
            mapped = as_integer(df, map_col).alias(map_col)
            bad = df.filter(mapped.is_null())[id_col].unique(maintain_order=True)
            if len(bad):
                raise ValueError(
                    f"{map_col!r} values that are missing or not integers, for subject IDs {bad.head(5).to_list()}"
                )
            df = df.with_columns(mapped)
        df = df.unique(maintain_order=True).sort(id_col)

        conflicting = df.filter(pl.col(id_col).is_duplicated())[id_col].unique(maintain_order=True)
        if len(conflicting):
            raise ValueError(f"Subject IDs with more than one {map_col!r} value, e.g. {conflicting.head(5).to_list()}")
        if map_col:
            # Two subject IDs with one value would be merged into one patient.
            shared = df.filter(pl.col(map_col).is_duplicated())[map_col].unique(maintain_order=True)
            if len(shared):
                raise ValueError(f"{map_col!r} values shared by more than one subject ID, e.g. {shared.head(5).to_list()}")
        logger.info(f"Number of patients in dataframe: {df.height}")

        if not map_col:
            map_col = "mapping"
            df = df.with_columns(pl.int_range(df.height, dtype=pl.Int64).alias(map_col))
        subject_id_mapping = dict(zip(df[id_col].to_list(), df[map_col].to_list()))

        # Save the mapping for reference.
        self.data_handler.save(df, "subject_id_mapping")
        self.data_handler.close()
        return subject_id_mapping

    def process_tables(self, subject_id_mapping: Optional[Dict[str, int]] = None) -> None:
        """Process each table in its own worker; every table runs to the end, then any failures are raised together."""
        worker_tasks = [
            (
                table_name,
                table_config,
                self.cfg.paths.output,
                self.cfg.write_file_type,
                self.cfg.chunksize,
                self.cfg.test,
                subject_id_mapping,
            )
            for table_name, table_config in self.cfg["tables"].items()
        ]

        logger.info(f"Starting multiprocessing pool with {self.cfg.num_workers} workers. Test enabled: {self.cfg.test}")

        # Fresh worker processes: forking a process that runs polars' threads can deadlock.
        context = multiprocessing.get_context("spawn")
        queue = context.Queue()
        root = logging.getLogger()
        listener = logging.handlers.QueueListener(queue, *root.handlers, respect_handler_level=True)
        listener.start()
        try:
            with context.Pool(self.cfg.num_workers, initializer=log_to_queue, initargs=(queue, root.level)) as pool:
                worker_results = pool.map(process_single_table_worker, worker_tasks)
                # Let the workers exit and flush their log records; leaving the block would terminate them.
                pool.close()
                pool.join()
        finally:
            listener.stop()

        failed = {task[0]: result for task, result in zip(worker_tasks, worker_results) if isinstance(result, str)}
        results = get_data_quality_summary([result for result in worker_results if not isinstance(result, str)])
        if results is not None:
            print(format_data_quality_summary(results))
        else:
            logger.warning("Data-quality summary skipped due to tracking failure.")

        if failed:
            raise RuntimeError(
                f"{len(failed)} tables failed; their output was removed: "
                + "; ".join(f"{table}: {error}" for table, error in failed.items())
            )
