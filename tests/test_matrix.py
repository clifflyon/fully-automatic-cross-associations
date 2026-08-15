"""Tests for matrix costs, cluster bookkeeping, and initialization."""

import numpy as np
import pytest
from scipy.sparse import csc_matrix

from cross_associations.cluster_search import available_datasets, load_dataset
from cross_associations.matrix import (
    Matrix,
    _rc_cluster_cost,
    entropy_bits,
    int_bits,
    logstar,
)


def _brute_non_zero_counts(matrix):
    counts = np.zeros((matrix.num_row_clusters, matrix.num_col_clusters))
    dense = matrix.matrix.toarray()
    for row, row_cluster in enumerate(matrix.row_clusters):
        for column, col_cluster in enumerate(matrix.col_clusters):
            counts[row_cluster, col_cluster] += dense[row, column]
    return counts


def test_encoding_helpers_are_defined_at_zero_without_mutating_inputs():
    probabilities = np.array([0.0, 0.5, 1.0])
    integers = np.array([0, 1, 2, 3])

    assert entropy_bits(probabilities)[1:].tolist() == pytest.approx([1.0, 0.0])
    assert np.isfinite(entropy_bits(probabilities)[0])
    assert int_bits(integers).tolist() == [0, 0, 1, 2]
    assert probabilities.tolist() == [0.0, 0.5, 1.0]
    assert integers.tolist() == [0, 1, 2, 3]
    assert [logstar(value) for value in (0, 1, 2, 4, 16)] == [0, 0, 1, 2, 3]
    assert _rc_cluster_cost([2, 2]) == 3


def test_initial_matrix_properties_and_homogeneous_cost():
    matrix = Matrix(csc_matrix(np.ones((2, 3))))

    assert matrix.matrix.shape == (2, 3)
    assert matrix.row_clusters == [0, 0]
    assert matrix.col_clusters == [0, 0, 0]
    assert matrix.row_cluster_sizes == [2]
    assert matrix.col_cluster_sizes == [3]
    assert matrix.co_cluster_sizes.tolist() == [[6]]
    assert matrix.D_non_zero.tolist() == [[6]]
    assert matrix.cost[1] == 0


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
    np.testing.assert_array_equal(matrix.D_non_zero, _brute_non_zero_counts(matrix))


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


def test_incremental_row_and_column_updates_match_full_recalculation():
    matrix = Matrix(csc_matrix(np.eye(3)))
    matrix.cost
    matrix.hstack_dnz()
    matrix.update_col_cluster(0, 1)
    matrix.vstack_dnz()
    matrix.update_row_cluster(1, 1)

    np.testing.assert_array_equal(matrix.D_non_zero, _brute_non_zero_counts(matrix))
    assert matrix.cluster_members(1, orientation="row") == [1]
    assert matrix.cluster_members(1, orientation="col") == [0]


def test_defrag_removes_empty_clusters_and_transforms_both_axes():
    matrix = Matrix(csc_matrix(np.eye(3)))
    matrix.cost
    matrix.hstack_dnz()
    matrix.update_col_cluster(0, 1)
    matrix.vstack_dnz()
    matrix.update_row_cluster(2, 1)

    transformed = matrix.transformed_matrix.toarray()
    matrix.update_col_cluster(0, 0)
    matrix.update_row_cluster(2, 0)
    matrix.defrag_clusters()

    assert transformed.shape == (3, 3)
    assert matrix.num_row_clusters == 1
    assert matrix.num_col_clusters == 1


def test_self_graph_requires_square_matrix_and_equal_initial_cluster_counts():
    with pytest.raises(ValueError, match="square"):
        Matrix(csc_matrix((2, 3)), self_graph=True)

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
    np.testing.assert_array_equal(matrix.D_non_zero, _brute_non_zero_counts(matrix))
    assert matrix.cluster_members(1, orientation="self") == [1]


def test_self_graph_operations_reject_regular_matrix():
    matrix = Matrix(csc_matrix(np.eye(2)))

    with pytest.raises(ValueError, match="self-graph"):
        matrix.update_self_graph_cluster(0, 0)
    with pytest.raises(ValueError, match="self-graph"):
        matrix.max_entropy_cluster(orientation="self")


@pytest.mark.parametrize("method", ["cluster_members", "max_entropy_cluster"])
def test_invalid_orientation_is_rejected(method):
    matrix = Matrix(csc_matrix(np.eye(2)))

    with pytest.raises(ValueError, match="orientation"):
        getattr(matrix, method)(0, orientation="diagonal") \
            if method == "cluster_members" \
            else getattr(matrix, method)(orientation="diagonal")


@pytest.mark.filterwarnings("error")
def test_empty_temporary_cluster_does_not_warn():
    matrix = Matrix(csc_matrix(np.eye(2)))
    matrix.cost  # Populate the cached non-zero counts.
    matrix.hstack_dnz()  # Add the empty cluster used during a split.

    total_cost, block_cost = matrix.cost

    assert np.isfinite(total_cost)
    assert np.isfinite(block_cost)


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
