"""
perform a cluster search
"""
import argparse
import logging
import random
import sys
from collections import namedtuple
from math import inf
from pathlib import Path

import numpy as np
import scipy.io
import scipy.sparse

from cross_associations.matrix import Matrix
from cross_associations.plots import plot_shaded

EPSILON = 1e-05
DATA_DIR = Path(__file__).parent / "data"
DATASETS = (
    "CP",
    "NCP",
    "NZipf",
    "NoisyZipf",
    "PZipf",
    "PureCP",
    "PureZipf",
)


logging.basicConfig()
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


class CostTracker:
    """
    Convenience cost tracking
    """

    def __init__(self):
        self._cost_history = [(0, 0), (0, 0)]

    def track(self, cost):
        """
        Add an observation to the history
        :param cost: tuple of total and block costs
        """
        self._cost_history.append(cost)

    @property
    def current_cost_str(self):
        """
        Construct a human-readable string
        """
        current_cost = self._cost_history[-1]
        previous_cost = self._cost_history[-2]
        return "Global: {} ({}) Block-encoding: {} ({})".format(
            current_cost[0],
            current_cost[0] - previous_cost[0],
            current_cost[1],
            current_cost[1] - previous_cost[1]
        )

    @property
    def matlab_style_cost(self):
        """
        cost 8233 (C2: 8205)
        """
        return "cost {:.0f} (C2: {:.0f})".format(*self._cost_history[-1])

    @property
    def current_block_cost(self):
        """
        Get the current block encoding cost
        """
        return self._cost_history[-1][1]

    @property
    def current_total_cost(self):
        """
        Get the current total cost
        """
        return self._cost_history[-1][0]

    def global_improved(self):
        """
        Evaluate whether the global cost went down
        """
        return self._cost_history[-1][0] < self._cost_history[-2][0]

    def block_improved(self):
        """
        Evaluate whether the block cost went down
        """
        return self._cost_history[-1][1] < self._cost_history[-2][1]


class ClusterSearch:
    """
    Search for a good clustering: add a new cluster, reshape old clusters
    """

    def __init__(
            self,
            matrix_object,
            random_seed=42,
            initial_row_clusters=1,
            initial_col_clusters=1):
        self._matrix = matrix_object
        self._matrix.initialize_clusters(
            num_row_clusters=initial_row_clusters,
            num_col_clusters=initial_col_clusters,
        )
        self._random_seed = random_seed
        self._tracker = CostTracker()
        np.random.seed(self._random_seed)
        random.seed(self._random_seed)
        self.best_cost = inf
        self.best_so_far = None

    def track(self):
        """
        Add a tracking observation to the history
        """
        self._tracker.track(self._matrix.cost)

    def get_cost_string(self, style="col"):
        if style == 'col':
            fstring = '## (k={:d}) l={:d} Current {}'
        elif style == 'row':
            fstring = '## k={:d} (l={:d}) Current {}'
        elif style == 'final':
            fstring = '## k={:d} l={:d} Final {}'
        else:
            raise ValueError("style must be 'col', 'row', or 'final'")
        return fstring.format(
            self._matrix.num_row_clusters,
            self._matrix.num_col_clusters,
            self._tracker.matlab_style_cost
        )

    def update_best(self):
        if self._tracker.current_total_cost < self.best_cost:
            self.best_cost = self._tracker.current_total_cost
            self.best_so_far = (
                self._matrix.row_clusters[:],
                self._matrix.col_clusters[:])

    def run(self, show_plot=True):
        """
        Run the clustering algorithm
        """
        _axis = namedtuple("Axis", ("add_cluster", "reshape", "style"))
        col_axis = _axis(self.add_col_cluster, self.reshape_col, "col")
        row_axis = _axis(self.add_row_cluster, self.reshape_row, "row")
        if self._matrix.is_self_graph:
            axes = (_axis(
                self.add_self_graph_cluster,
                self.reshape_self_graph,
                "col",
            ),)
        else:
            axes = (col_axis, row_axis)
        self.track()
        self.update_best()
        logger.debug("## Starting {}".format(self._tracker.matlab_style_cost))
        while True:
            for axis in axes:
                axis.add_cluster()
                axis.reshape()
                self._matrix.defrag_clusters()
                self.track()
                logger.debug(self.get_cost_string(style=axis.style))
                self.update_best()
            if self._tracker.current_block_cost == 0:
                break
            if not self._tracker.global_improved():
                break
        (self._matrix._row_clusters,
         self._matrix._col_clusters) = self.best_so_far
        self._matrix.defrag_clusters()
        self.track()
        logger.debug(self.get_cost_string(style="final"))
        if show_plot:
            plot_shaded(self._matrix)
        return self._matrix

    def _reshape(self, orientation="row"):
        """
        Given a clustering, see if it can be improved.
        """
        if orientation == "row":
            cluster_labels = self._matrix.row_clusters
            update_function = self._matrix.update_row_cluster
        elif orientation == "col":
            cluster_labels = self._matrix.col_clusters
            update_function = self._matrix.update_col_cluster
        elif orientation == "self":
            if not self._matrix.is_self_graph:
                raise ValueError("self reshape requires a self-graph")
            cluster_labels = self._matrix.row_clusters
            update_function = self._matrix.update_self_graph_cluster
        else:
            raise ValueError("orientation must be 'row', 'col', or 'self'")
        cluster_ids = np.unique(cluster_labels)

        while True:
            start_cost = self._matrix.cost[1]
            for idx, _ in enumerate(cluster_labels):
                best_alternative = -1
                current_cost = float('inf')
                for alternative in cluster_ids:
                    update_function(idx, alternative)
                    new_cost = self._matrix.cost[1]
                    if new_cost < current_cost:
                        current_cost = new_cost
                        best_alternative = alternative
                update_function(idx, best_alternative)

            # in practice, reshape won't ever increase start cost
            if self._matrix.cost[1] >= start_cost:
                break

            logger.debug("Intermediate cost {:.0f} (C2: {:.0f})".format(
                *self._matrix.cost))

    def reshape_col(self):
        """
        reshape the column clusters
        """
        self._reshape(orientation="col")

    def reshape_row(self):
        """
        reshape the row clusters
        """
        self._reshape(orientation="row")

    def reshape_self_graph(self):
        """Reshape a self-graph while keeping row and column labels tied."""
        self._reshape(orientation="self")

    def add_col_cluster(self):
        """
        Add a new column cluster
        """
        self._add_cluster(orientation="col")

    def add_row_cluster(self):
        """
        Add a new row cluster
        """
        self._add_cluster(orientation="row")

    def add_self_graph_cluster(self):
        """Add one cluster shared by both axes of a self-graph."""
        self._add_cluster(orientation="self")

    def _add_cluster(self, orientation="row"):
        """
        Add a new row or column cluster
        """
        # do this while Dnz and Nxy will agree
        cluster_index, cluster_entropy = self._matrix.max_entropy_cluster(
            orientation=orientation)

        if orientation == "col":
            self._matrix.hstack_dnz()
            cluster_labels = self._matrix.col_clusters
            update_function = self._matrix.update_col_cluster
        elif orientation == "row":
            self._matrix.vstack_dnz()
            cluster_labels = self._matrix.row_clusters
            update_function = self._matrix.update_row_cluster
        elif orientation == "self":
            if not self._matrix.is_self_graph:
                raise ValueError("self cluster addition requires a self-graph")
            self._matrix.hstack_dnz()
            self._matrix.vstack_dnz()
            cluster_labels = self._matrix.row_clusters
            update_function = self._matrix.update_self_graph_cluster
        else:
            raise ValueError("orientation must be 'row', 'col', or 'self'")

        new_cluster_index = max(cluster_labels) + 1
        for idx in self._matrix.cluster_members(
                cluster_index, orientation=orientation):
            original = cluster_labels[idx]
            update_function(idx, new_cluster_index)
            new_entropy = self._matrix.entropy_of_cluster(
                cluster_index, orientation=orientation)
            if new_entropy <= cluster_entropy - EPSILON:
                cluster_entropy = new_entropy
            else:
                update_function(idx, original)


def available_datasets():
    """Return the names of the bundled datasets."""
    return [
        name
        for name in DATASETS
        if (DATA_DIR / "{}.mat".format(name)).is_file()
    ]


def load_dataset(dataset):
    """Load a bundled binary MATLAB or text-format Octave sparse matrix."""
    if dataset not in available_datasets():
        raise ValueError("unknown dataset: {}".format(dataset))

    mat_file = DATA_DIR / "{}.mat".format(dataset)
    with mat_file.open("rb") as file_handle:
        is_octave_text = file_handle.read(1) == b"#"

    if is_octave_text:
        matrix = _load_octave_sparse_matrix(mat_file)
    else:
        loaded_matrix = scipy.io.loadmat(mat_file, spmatrix=True)
        matrix = loaded_matrix[dataset]

    if not np.all(np.isin(matrix.data, (0, 1))):
        raise ValueError("dataset {} is not a binary matrix".format(dataset))
    return matrix


def _load_octave_sparse_matrix(mat_file):
    """Load the sparse text format produced by Octave's save command."""
    metadata = {}
    entries = []
    with mat_file.open(encoding="utf-8") as file_handle:
        for line in file_handle:
            if line.startswith("#"):
                key, separator, value = line[1:].partition(":")
                if separator:
                    metadata[key.strip()] = value.strip()
                continue
            if not line.strip():
                continue
            row, column, value = line.split()
            entries.append((int(row) - 1, int(column) - 1, float(value)))

    if metadata.get("type") != "sparse matrix":
        raise ValueError("unsupported Octave matrix type in {}".format(mat_file))
    if len(entries) != int(metadata["nnz"]):
        raise ValueError("incorrect sparse entry count in {}".format(mat_file))

    if entries:
        rows, columns, values = zip(*entries)
    else:
        rows, columns, values = (), (), ()
    return scipy.sparse.csc_matrix(
        (values, (rows, columns)),
        shape=(int(metadata["rows"]), int(metadata["columns"])),
    )


def run_dataset(
        dataset="NCP",
        show_plot=True,
        self_graph=False,
        initial_row_clusters=1,
        initial_col_clusters=1):
    """Run the clustering algorithm for a bundled dataset."""
    matrix = Matrix(load_dataset(dataset), self_graph=self_graph)
    cluster_search = ClusterSearch(
        matrix,
        initial_row_clusters=initial_row_clusters,
        initial_col_clusters=initial_col_clusters,
    )
    return cluster_search.run(show_plot=show_plot)


def main(argv=None):
    """
    Command-line entry point.
    """
    parser = argparse.ArgumentParser(
        description="Run fully-automatic cross associations on a bundled dataset."
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        default="NCP",
        choices=available_datasets(),
        help="dataset to cluster (default: NCP)",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="run without displaying the result plot",
    )
    parser.add_argument(
        "--self-graph",
        action="store_true",
        help="treat a square adjacency matrix as a graph over one vertex set",
    )
    parser.add_argument(
        "--initial-row-clusters",
        type=int,
        default=1,
        metavar="K",
        help="warm-start with K equal-mass row clusters (default: 1)",
    )
    parser.add_argument(
        "--initial-column-clusters",
        type=int,
        default=1,
        metavar="L",
        help="warm-start with L equal-mass column clusters (default: 1)",
    )
    args = parser.parse_args(argv)
    run_dataset(
        args.dataset,
        show_plot=not args.no_plot,
        self_graph=args.self_graph,
        initial_row_clusters=args.initial_row_clusters,
        initial_col_clusters=args.initial_column_clusters,
    )
    return 0

if __name__ == "__main__":
    sys.exit(main())
