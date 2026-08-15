"""Regression tests for matrix cost calculations."""

import numpy as np
import pytest
from scipy.sparse import csc_matrix

from cross_associations.matrix import Matrix


@pytest.mark.filterwarnings("error")
def test_empty_temporary_cluster_does_not_warn():
    matrix = Matrix(csc_matrix(np.eye(2)))
    matrix.cost  # Populate the cached non-zero counts.
    matrix.hstack_dnz()  # Add the empty cluster used during a split.

    total_cost, block_cost = matrix.cost

    assert np.isfinite(total_cost)
    assert np.isfinite(block_cost)
