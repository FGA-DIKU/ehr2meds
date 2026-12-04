"""Compare the frozen pandas preMEDS code (tests/legacy_pandas) with its polars port.

Delete together with tests/legacy_pandas once the port is merged.

Accepted differences: each normalisation in ``assert_same`` must be listed here with its reason.
- NaN counts as missing on both sides: pandas has no separate null for floats.
"""

import pandas as pd
import polars as pl
import polars.selectors as cs
from polars.testing import assert_frame_equal


def assert_same(expected: pd.DataFrame, actual: pl.DataFrame) -> None:
    """Fail unless the polars output equals the pandas output: same columns, types, values and row order.

    ``pl.from_pandas`` reads NaN as null and drops the pandas index; NaN in ``actual`` is read as null too.
    """
    assert_frame_equal(pl.from_pandas(expected), actual.with_columns(cs.float().fill_nan(None)), check_exact=True)
