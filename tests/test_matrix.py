"""Regression tests for matrix cost calculations."""

import numpy as np
import pytest
from scipy.sparse import csc_matrix

from cross_associations.cluster_search import available_datasets, load_dataset
from cross_associations.matrix import Matrix


@pytest.mark.filterwarnings("error")
def test_empty_temporary_cluster_does_not_warn():
    matrix = Matrix(csc_matrix(np.eye(2)))
    matrix.cost  # Populate the cached non-zero counts.
    matrix.hstack_dnz()  # Add the empty cluster used during a split.

    total_cost, block_cost = matrix.cost

    assert np.isfinite(total_cost)
    assert np.isfinite(block_cost)


def test_self_graph_requires_square_matrix():
    with pytest.raises(ValueError, match="square"):
        Matrix(csc_matrix((2, 3)), self_graph=True)


def test_mass_initialization_builds_non_empty_clusters_and_correct_counts():
    data = csc_matrix(
        np.array(
            [
                [1, 0, 0, 0],
                [1, 1, 0, 0],
                [1, 1, 1, 0],
                [1, 1, 1, 1],
            ]
        )
    )
    matrix = Matrix(data)

    matrix.initialize_clusters(2, 2)

    assert all(size > 0 for size in matrix.row_cluster_sizes)
    assert all(size > 0 for size in matrix.col_cluster_sizes)
    assert matrix.D_non_zero.sum() == data.nnz


def test_mass_initialization_falls_back_to_equal_sizes_for_zero_mass():
    matrix = Matrix(csc_matrix((5, 4)))

    matrix.initialize_clusters(2, 2)

    assert sorted(matrix.row_cluster_sizes) == [2, 3]
    assert sorted(matrix.col_cluster_sizes) == [2, 2]


@pytest.mark.parametrize("num_clusters", [0, 5])
def test_mass_initialization_rejects_invalid_cluster_count(num_clusters):
    matrix = Matrix(csc_matrix((4, 4)))

    with pytest.raises(ValueError, match="cluster count"):
        matrix.initialize_clusters(num_clusters, 1)


def test_self_graph_requires_equal_initial_cluster_counts():
    matrix = Matrix(csc_matrix(np.eye(3)), self_graph=True)

    with pytest.raises(ValueError, match="equal"):
        matrix.initialize_clusters(1, 2)


def test_self_graph_move_keeps_labels_tied_and_counts_consistent():
    data = csc_matrix(
        np.array(
            [
                [1, 1, 0],
                [0, 0, 1],
                [1, 0, 0],
            ]
        )
    )
    matrix = Matrix(data, self_graph=True)
    matrix.cost
    matrix.hstack_dnz()
    matrix.vstack_dnz()

    matrix.update_self_graph_cluster(1, 1)

    assert matrix.is_self_graph
    assert matrix.row_clusters == matrix.col_clusters
    np.testing.assert_array_equal(matrix.D_non_zero, [[2, 1], [1, 0]])
    assert matrix.cluster_members(1, orientation="self") == [1]


@pytest.mark.parametrize(
    ("dataset", "shape"),
    [
        ("CP", (295, 30)),
        ("NCP", (295, 30)),
        ("NZipf", (810, 900)),
        ("NoisyZipf", (810, 900)),
        ("PZipf", (810, 900)),
        ("PureCP", (295, 30)),
        ("PureZipf", (810, 900)),
    ],
)
def test_bundled_dataset_loads_as_binary_sparse_matrix(dataset, shape):
    matrix = load_dataset(dataset)

    assert matrix.shape == shape
    assert np.all(np.isin(matrix.data, (0, 1)))
    assert dataset in available_datasets()
