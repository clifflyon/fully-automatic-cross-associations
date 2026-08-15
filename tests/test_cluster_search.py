"""Tests for search control flow, loaders, and the command-line interface."""

import logging

import numpy as np
import pytest
from scipy.sparse import csc_matrix

from cross_associations import cluster_search
from cross_associations.cluster_search import ClusterSearch, CostTracker
from cross_associations.matrix import Matrix


def test_cost_tracker_reports_history_and_improvements():
    tracker = CostTracker()
    tracker.track((10, 8))

    assert tracker.current_total_cost == 10
    assert tracker.current_block_cost == 8
    assert tracker.current_cost_str == (
        "Global: 10 (10) Block-encoding: 8 (8)"
    )
    assert tracker.matlab_style_cost == "cost 10 (C2: 8)"
    assert not tracker.global_improved()
    assert not tracker.block_improved()

    tracker.track((9, 7))
    assert tracker.global_improved()
    assert tracker.block_improved()


def test_search_formats_cost_and_rejects_unknown_style():
    search = ClusterSearch(Matrix(csc_matrix(np.eye(2))))
    search.track()

    assert search.get_cost_string("col").startswith("## (k=1) l=1")
    assert search.get_cost_string("row").startswith("## k=1 (l=1)")
    assert search.get_cost_string("final").startswith("## k=1 l=1 Final")
    with pytest.raises(ValueError, match="style"):
        search.get_cost_string("unknown")


def test_regular_search_finds_clean_cross_association(caplog):
    data = np.block(
        [
            [np.ones((3, 2)), np.zeros((3, 2))],
            [np.zeros((3, 2)), np.ones((3, 2))],
        ]
    )
    matrix = Matrix(csc_matrix(data))

    with caplog.at_level(logging.DEBUG):
        result = ClusterSearch(
            matrix,
            initial_row_clusters=2,
            initial_col_clusters=2,
        ).run(show_plot=False)

    assert result is matrix
    assert matrix.num_row_clusters == 2
    assert matrix.num_col_clusters == 2
    assert matrix.cost[1] == 0
    assert "Final cost" in caplog.text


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


def test_invalid_search_orientation_is_rejected():
    search = ClusterSearch(Matrix(csc_matrix(np.eye(2))))

    with pytest.raises(ValueError, match="orientation"):
        search._reshape("diagonal")
    with pytest.raises(ValueError, match="orientation"):
        search._add_cluster("diagonal")
    with pytest.raises(ValueError, match="self-graph"):
        search.reshape_self_graph()
    with pytest.raises(ValueError, match="self-graph"):
        search.add_self_graph_cluster()


def test_unknown_dataset_is_rejected():
    with pytest.raises(ValueError, match="unknown dataset"):
        cluster_search.load_dataset("missing")


def test_octave_sparse_loader_supports_empty_matrix(tmp_path):
    mat_file = tmp_path / "empty.mat"
    mat_file.write_text(
        "# type: sparse matrix\n# nnz: 0\n# rows: 2\n# columns: 3\n",
        encoding="utf-8",
    )

    matrix = cluster_search._load_octave_sparse_matrix(mat_file)

    assert matrix.shape == (2, 3)
    assert matrix.nnz == 0


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        (
            "# type: matrix\n# nnz: 0\n# rows: 1\n# columns: 1\n",
            "unsupported Octave matrix type",
        ),
        (
            "# type: sparse matrix\n# nnz: 2\n# rows: 1\n# columns: 1\n1 1 1\n",
            "incorrect sparse entry count",
        ),
    ],
)
def test_octave_sparse_loader_validates_metadata(tmp_path, contents, message):
    mat_file = tmp_path / "bad.mat"
    mat_file.write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        cluster_search._load_octave_sparse_matrix(mat_file)


def test_run_dataset_passes_options_to_search(monkeypatch):
    data = csc_matrix(np.eye(4))
    monkeypatch.setattr(cluster_search, "load_dataset", lambda dataset: data)

    result = cluster_search.run_dataset(
        "anything",
        show_plot=False,
        self_graph=True,
        initial_row_clusters=2,
        initial_col_clusters=2,
    )

    assert result.is_self_graph
    assert result.row_clusters == result.col_clusters


def test_main_parses_cli_options(monkeypatch):
    calls = []
    monkeypatch.setattr(
        cluster_search,
        "run_dataset",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )

    return_code = cluster_search.main(
        [
            "CP",
            "--no-plot",
            "--initial-row-clusters",
            "2",
            "--initial-column-clusters",
            "3",
        ]
    )

    assert return_code == 0
    assert calls == [
        (
            ("CP",),
            {
                "show_plot": False,
                "self_graph": False,
                "initial_row_clusters": 2,
                "initial_col_clusters": 3,
            },
        )
    ]


def test_main_rejects_unknown_dataset():
    with pytest.raises(SystemExit) as error:
        cluster_search.main(["missing"])

    assert error.value.code == 2
