"""Focused tests for cluster search behavior."""

import numpy as np
import pytest
from scipy.sparse import csc_matrix

from cross_associations.cluster_search import ClusterSearch
from cross_associations.matrix import Matrix


def test_self_graph_search_finds_communities_and_keeps_partition_tied():
    clique = np.ones((3, 3)) - np.eye(3)
    data = np.block(
        [
            [clique, np.zeros((3, 3))],
            [np.zeros((3, 3)), clique],
        ]
    )
    matrix = Matrix(csc_matrix(data), self_graph=True)

    ClusterSearch(matrix).run(show_plot=False)

    assert matrix.num_row_clusters == matrix.num_col_clusters == 2
    assert matrix.row_clusters == matrix.col_clusters
    assert len(set(matrix.row_clusters[:3])) == 1
    assert len(set(matrix.row_clusters[3:])) == 1
    assert matrix.row_clusters[0] != matrix.row_clusters[3]


def test_search_can_warm_start_with_equal_mass_clusters():
    matrix = Matrix(csc_matrix(np.eye(4)))

    search = ClusterSearch(
        matrix,
        initial_row_clusters=2,
        initial_col_clusters=2,
    )

    assert search._matrix.num_row_clusters == 2
    assert search._matrix.num_col_clusters == 2


def test_self_graph_search_rejects_untied_warm_start():
    matrix = Matrix(csc_matrix(np.eye(4)), self_graph=True)

    with pytest.raises(ValueError, match="equal"):
        ClusterSearch(
            matrix,
            initial_row_clusters=2,
            initial_col_clusters=1,
        )
