import numpy as np
import pandas as pd
import polars as pl
import pytest
from tests.parity import assert_same


def test_assert_same_ignores_only_representation():
    # NaN vs null and the pandas index are representation, not data.
    expected = pd.DataFrame({"code": ["A", None], "value": [1.5, np.nan]}, index=[7, 3])
    assert_same(expected, pl.DataFrame({"code": ["A", None], "value": [1.5, None]}))


@pytest.mark.parametrize(
    "actual",
    [
        pl.DataFrame({"x": [1.0, 2.0]}),  # int vs float
        pl.DataFrame({"x": [2, 1]}),  # row order
        pl.DataFrame({"x": [1, 2], "y": [0, 0]}),  # extra column
    ],
)
def test_assert_same_catches_real_differences(actual):
    with pytest.raises(AssertionError):
        assert_same(pd.DataFrame({"x": [1, 2]}), actual)
