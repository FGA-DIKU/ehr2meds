#!/usr/bin/env python
"""Insert interval header rows across each subject's timeline, including empty gaps."""

from __future__ import annotations

from collections.abc import Callable

import polars as pl
from MEDS_transforms.stages import Stage
from omegaconf import DictConfig, ListConfig

from ..utils import ensure_datetime_column


def identify_bounds(
    timed: pl.LazyFrame,
    start_after: list[str],
    end_before: list[str],
) -> pl.LazyFrame:
    """Per-subject non-overlapping ``raw_start`` / ``raw_end`` windows.

    Each ``start_after`` match opens a window that runs until the next ``end_before``
    match (or the subject's last time). Extra starts inside an open window are ignored.
    """
    maxes = timed.group_by("subject_id").agg(raw_max=pl.col("time").max())

    if not start_after:
        start = pl.col("time").min()
        if not end_before:
            return timed.group_by("subject_id").agg(raw_start=start, raw_end=pl.col("time").max())
        end = pl.col("time").filter(
            pl.any_horizontal(*(pl.col("code").str.starts_with(p) for p in end_before))
        ).min()
        return (
            timed.group_by("subject_id")
            .agg(raw_start=start, raw_end=end, raw_max=pl.col("time").max())
            .select("subject_id", "raw_start", raw_end=pl.col("raw_end").fill_null(pl.col("raw_max")))
        )

    starts = (
        timed.filter(pl.any_horizontal(*(pl.col("code").str.starts_with(p) for p in start_after)))
        .select("subject_id", raw_start=pl.col("time"))
        .sort("subject_id", "raw_start")
    )
    if not end_before:
        # No closer: one window from the first start to the subject's last time.
        return (
            starts.group_by("subject_id")
            .agg(raw_start=pl.col("raw_start").min())
            .join(maxes, on="subject_id")
            .select("subject_id", "raw_start", raw_end=pl.col("raw_max"))
        )

    ends = (
        timed.filter(pl.any_horizontal(*(pl.col("code").str.starts_with(p) for p in end_before)))
        .select("subject_id", end_time=pl.col("time"))
        .sort("subject_id", "end_time")
    )
    # Pair each start with the next end at/after it; keep the earliest start per end
    # so windows do not overlap (later starts that would share an end are dropped).
    return (
        starts.join_asof(
            ends,
            left_on="raw_start",
            right_on="end_time",
            by="subject_id",
            strategy="forward",
            check_sortedness=False,
        )
        .join(maxes, on="subject_id")
        .with_columns(raw_end=pl.col("end_time").fill_null(pl.col("raw_max")))
        .sort("subject_id", "raw_start")
        .unique(["subject_id", "raw_end"], keep="first")
        .select("subject_id", "raw_start", "raw_end")
    )


@Stage.register(is_metadata=False)
def add_interval_rows(
    stage_cfg: DictConfig,
) -> Callable[[pl.LazyFrame], pl.LazyFrame]:
    """Insert a header at every interval from each subject's first to last timed event.

    Unlike change-triggered markers, this fills **empty** intervals too: take
    ``truncate(min(time))`` … ``truncate(max(time))`` per subject and emit one
    row per step, even when no real events fall in that period.

    Typical use::

        - add_interval_rows:
            header: "## New Month"
            interval: 1mo
            start_after: ["Diagnosis"]
            end_before: ["Birth outcome"]

    Args:
        stage_cfg:
            - header: Code for marker rows (default: ``"## Interval"``).
            - interval: Polars range/truncate every-string (``1mo``, ``1y``, ``30d``, …).
              ``time`` is accepted as an alias.
            - delimiter: Joiner between header and optional period label (default: ``"//"``).
            - include_period: If true, append the period start as ``YYYY-MM-DD`` (default: false).
            - start_after: Optional list of code prefixes; each match opens a window.
              Subjects with no match are skipped.
            - end_before: Optional list of code prefixes; each open window closes at the next
              match. Windows do not overlap. If no match, use the subject's last time.

    Examples:
        >>> from datetime import datetime
        >>> df = pl.DataFrame({
        ...     "subject_id": [1, 1],
        ...     "time": [datetime(2020, 1, 15), datetime(2020, 3, 3)],
        ...     "code": ["A", "B"],
        ... }).lazy()
        >>> fn = add_interval_rows(DictConfig({
        ...     "header": "## New Month",
        ...     "interval": "1mo",
        ... }))
        >>> fn(df).collect().select("subject_id", "time", "code")
        shape: (5, 3)
        ┌────────────┬─────────────────────┬──────────────┐
        │ subject_id ┆ time                ┆ code         │
        │ ---        ┆ ---                 ┆ ---          │
        │ i64        ┆ datetime[μs]        ┆ str          │
        ╞════════════╪═════════════════════╪══════════════╡
        │ 1          ┆ 2020-01-01 00:00:00 ┆ ## New Month │
        │ 1          ┆ 2020-01-15 00:00:00 ┆ A            │
        │ 1          ┆ 2020-02-01 00:00:00 ┆ ## New Month │
        │ 1          ┆ 2020-03-01 00:00:00 ┆ ## New Month │
        │ 1          ┆ 2020-03-03 00:00:00 ┆ B            │
        └────────────┴─────────────────────┴──────────────┘
    """

    header = str(stage_cfg.get("header", "## Interval"))
    delimiter = str(stage_cfg.get("delimiter", "//"))
    interval = stage_cfg.get("interval", stage_cfg.get("time", "1mo"))
    if interval is None:
        raise ValueError("add_interval_rows requires `interval` (or `time`), e.g. '1mo' or '30d'")
    interval = str(interval)
    include_period = bool(stage_cfg.get("include_period", False))
    header_with_delimiter = f"{header}{delimiter}" if header else header

    start_after = stage_cfg.get("start_after") or []
    end_before = stage_cfg.get("end_before") or []
    if not isinstance(start_after, ListConfig | list) or not isinstance(end_before, ListConfig | list):
        raise ValueError("start_after and end_before must be lists of code prefixes")
    start_after = [str(p) for p in start_after if p]
    end_before = [str(p) for p in end_before if p]

    def add_interval_rows_fn(df: pl.LazyFrame) -> pl.LazyFrame:
        df = ensure_datetime_column(df, "time")
        original_schema = df.collect_schema()
        time_dtype = original_schema["time"]

        timed = df.filter(pl.col("time").is_not_null())
        bounds = identify_bounds(timed, start_after, end_before)

        spans = (
            bounds.with_columns(
                start=pl.col("raw_start").dt.truncate(interval),
                end=pl.col("raw_end").dt.truncate(interval),
            )
            .filter(
                pl.col("start").is_not_null()
                & pl.col("end").is_not_null()
                & (pl.col("end") >= pl.col("start"))
            )
            .with_columns(
                period=pl.datetime_ranges(
                    pl.col("start"),
                    pl.col("end"),
                    interval=interval,
                    closed="both",
                )
            )
            .explode("period")
            .select(
                pl.col("subject_id"),
                pl.col("period").cast(time_dtype).alias("time"),
            )
            # Adjacent windows can share a truncated bucket; keep one marker per time.
            .unique(["subject_id", "time"])
        )

        if include_period:
            code_expr = pl.lit(header_with_delimiter) + pl.col("time").dt.strftime("%Y-%m-%d")
        else:
            code_expr = pl.lit(header)

        marker_exprs: list[pl.Expr] = []
        for col_name, col_dtype in original_schema.items():
            if col_name == "code":
                marker_exprs.append(code_expr.alias("code"))
            elif col_name in {"subject_id", "time"}:
                marker_exprs.append(pl.col(col_name))
            else:
                marker_exprs.append(pl.lit(None, dtype=col_dtype).alias(col_name))

        markers = spans.select(*marker_exprs).with_columns(__is_actual=pl.lit(False))
        actual = df.with_columns(__is_actual=pl.lit(True))

        # Interval markers sort before real events at the same timestamp.
        return (
            pl.concat([markers, actual], how="vertical")
            .sort(["subject_id", "time", "__is_actual"], nulls_last=True)
            .drop("__is_actual")
        )

    return add_interval_rows_fn
