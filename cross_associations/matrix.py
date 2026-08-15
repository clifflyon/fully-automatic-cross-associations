"""Sparse binary matrix and the statistics used by cross-associations."""
# pylint: disable=invalid-name

from collections import Counter

import numpy as np
from numpy import ceil, exp, log2
from scipy import sparse


def entropy_bits(ary):
    """ -log2 of ary, defining -log2(0) ~approx Inf """
    return -log2(np.asarray(ary) + exp(-700))


def logstar(num):
    """ log-star (universal integer code length) of num """
    ell = 0
    while num > 1:
        ell += 1
        num = log2(num)
    return ell


def int_bits(ary):
    """ log2 of A, defining log2(0) = 0 and rounding up """
    ary = np.asarray(ary)
    return ceil(log2(np.where(ary == 0, 1, ary)))


def _rc_cluster_cost(ary):
    """ cluster cost for row and column groupings helper """
    dim = len(ary)
    cst = np.cumsum(ary)
    cst = cst[::-1] - dim + range(1, dim + 1)
    return sum(int_bits(cst))


class Matrix:
    """Sparse binary matrix and its cross-association parameters."""

    def __init__(self, matrix_object, self_graph=False):
        self._matrix = sparse.csc_matrix(matrix_object, copy=True)
        self._matrix.sum_duplicates()
        self._matrix.eliminate_zeros()
        num_rows, num_cols = self._matrix.shape
        if num_rows == 0 or num_cols == 0:
            raise ValueError("matrix dimensions must be positive")
        if self_graph and num_rows != num_cols:
            raise ValueError("a self-graph adjacency matrix must be square")
        self._self_graph = self_graph
        self._row_clusters = np.zeros(num_rows, dtype=np.int64)
        self._col_clusters = np.zeros(num_cols, dtype=np.int64)
        self._row_cluster_sizes = np.array([num_rows], dtype=np.int64)
        self._col_cluster_sizes = np.array([num_cols], dtype=np.int64)
        self._D_non_zero = None
        self._csr_copy = self._matrix.tocsr()

        # CSR does not store a row index for each value. Cache it once so a
        # block-count table can be rebuilt in one vectorized pass over edges.
        self._edge_rows = np.repeat(
            np.arange(num_rows, dtype=np.int64),
            np.diff(self._csr_copy.indptr),
        )

    @property
    def matrix(self):
        """
        Return the sparse matrix object
        """
        return self._matrix

    @property
    def is_self_graph(self):
        """Whether rows and columns represent the same set of vertices."""
        return self._self_graph

    @property
    def col_clusters(self):
        """
        Return array of column cluster assignments
        """
        return self._col_clusters.tolist()

    @property
    def row_clusters(self):
        """
        Return array of row cluster assignments
        """
        return self._row_clusters.tolist()

    def cluster_snapshot(self):
        """Return a detached snapshot of both cluster assignments."""
        return self.row_clusters, self.col_clusters

    def restore_clusters(self, snapshot):
        """Restore assignments and invalidate all derived statistics."""
        row_clusters, col_clusters = snapshot
        if len(row_clusters) != self._matrix.shape[0] or \
                len(col_clusters) != self._matrix.shape[1]:
            raise ValueError("cluster snapshot dimensions do not match the matrix")
        row_clusters = np.asarray(row_clusters, dtype=np.int64)
        col_clusters = np.asarray(col_clusters, dtype=np.int64)
        if self._self_graph and not np.array_equal(row_clusters, col_clusters):
            raise ValueError("self-graph cluster snapshot must be tied")

        self._row_clusters = row_clusters.copy()
        self._col_clusters = col_clusters.copy()
        self._row_cluster_sizes = np.bincount(self._row_clusters)
        self._col_cluster_sizes = np.bincount(self._col_clusters)
        self._D_non_zero = None

    @staticmethod
    def _resequence(cluster_labels):
        """
        Return cluster indexes resequenced without gaps.
        :param cluster_labels: the cluster index values
        """
        _, labels = np.unique(cluster_labels, return_inverse=True)
        return labels

    def defrag_clusters(self):
        """
        Remove empty clusters
        """
        row_ids = np.unique(self._row_clusters)
        col_ids = np.unique(self._col_clusters)
        block_counts = self.D_non_zero[np.ix_(row_ids, col_ids)]

        self._row_clusters = self._resequence(self._row_clusters)
        self._col_clusters = self._resequence(self._col_clusters)
        self._row_cluster_sizes = self._row_cluster_sizes[row_ids]
        self._col_cluster_sizes = self._col_cluster_sizes[col_ids]
        self._D_non_zero = block_counts
        if self._self_graph:
            assert np.array_equal(self._row_clusters, self._col_clusters)

    @property
    def row_cluster_sizes(self):
        """
        Return array of row cluster sizes, including empty clusters
        """
        return self._row_cluster_sizes.tolist()

    @property
    def col_cluster_sizes(self):
        """
        Return array of col cluster sizes, including empty clusters
        """
        return self._col_cluster_sizes.tolist()

    @property
    def num_row_clusters(self):
        """
        Return the number of row clusters
        """
        return len(self._row_cluster_sizes)

    @property
    def num_col_clusters(self):
        """
        Return the number of column clusters
        """
        return len(self._col_cluster_sizes)

    @property
    def D_non_zero(self):
        """
        Return the non-zero counts of the cross associations.

        This is a heavy computation, so we cache and update as much as
        possible
        """
        if self._D_non_zero is None:
            self._D_non_zero = self._rebuild_non_zero_counts()
        return self._D_non_zero

    def _rebuild_non_zero_counts(self):
        """Count nonzeros by row/column cluster in one pass over the edges."""
        block_ids = (
            self._row_clusters[self._edge_rows] * self.num_col_clusters
            + self._col_clusters[self._csr_copy.indices]
        )
        return np.bincount(
            block_ids,
            weights=self._csr_copy.data,
            minlength=self.num_row_clusters * self.num_col_clusters,
        ).reshape(self.num_row_clusters, self.num_col_clusters)

    @property
    def co_cluster_sizes(self):
        """
        Return the co-cluster sizes (Nxy)
        """
        return np.outer(
            self._row_cluster_sizes,
            self._col_cluster_sizes,
        )

    def _entropy_terms(self):
        Dnz = self.D_non_zero
        Nxy = self.co_cluster_sizes
        Dz = Nxy - Dnz

        assert np.all(Dnz >= 0)
        assert np.all(Dz >= 0)

        # Empty temporary clusters have no entropy contribution. Avoid
        # evaluating 0 / 0 for their blocks, which otherwise emits warnings.
        Pz = np.divide(Dz, Nxy, out=np.zeros_like(Dz), where=Nxy != 0)
        Pnz = np.divide(Dnz, Nxy, out=np.zeros_like(Dnz), where=Nxy != 0)
        entropy_terms = np.multiply(Dz, entropy_bits(Pz)) + \
            np.multiply(Dnz, entropy_bits(Pnz))
        return entropy_terms

    def _code_lengths(self):
        """Return the zero/one code lengths for the current block model."""
        block_sizes = self.co_cluster_sizes
        nonzeros = self.D_non_zero
        zeros = block_sizes - nonzeros
        zero_probability = np.divide(
            zeros,
            block_sizes,
            out=np.zeros_like(zeros),
            where=block_sizes != 0,
        )
        nonzero_probability = np.divide(
            nonzeros,
            block_sizes,
            out=np.zeros_like(nonzeros),
            where=block_sizes != 0,
        )
        return entropy_bits(zero_probability), entropy_bits(nonzero_probability)

    def regroup(self, orientation="row"):
        """Perform one sparse ReGroup assignment sweep.

        Block counts, cluster sizes, and sparse storage stay encapsulated here;
        the search controller only decides which axis to regroup.
        """
        if orientation == "row":
            return self._regroup_rows()
        if orientation == "col":
            return self._regroup_columns()
        if orientation == "self":
            if not self._self_graph:
                raise ValueError("self regrouping requires a self-graph")
            return self._regroup_self_graph()
        raise ValueError("orientation must be 'row', 'col', or 'self'")

    def _regroup_rows(self):
        """Assign every row from sparse edge counts and a fixed block model."""
        zero_bits, nonzero_bits = self._code_lengths()
        edge_delta = nonzero_bits - zero_bits
        zero_costs = zero_bits @ self._col_cluster_sizes
        new_labels = np.empty(len(self._row_clusters), dtype=np.int64)

        for row in range(len(new_labels)):
            start, end = self._csr_copy.indptr[row:row + 2]
            columns = self._csr_copy.indices[start:end]
            scores = zero_costs.copy()
            if len(columns):
                groups = self._col_clusters[columns]
                scores += edge_delta[:, groups] @ self._csr_copy.data[start:end]
            new_labels[row] = np.argmin(scores)

        if np.array_equal(new_labels, self._row_clusters):
            return False
        self._row_clusters = new_labels
        self._row_cluster_sizes = np.bincount(
            new_labels,
            minlength=self.num_row_clusters,
        )
        self._D_non_zero = None
        return True

    def _regroup_columns(self):
        """Assign every column from sparse edge counts and a fixed block model."""
        zero_bits, nonzero_bits = self._code_lengths()
        edge_delta = nonzero_bits - zero_bits
        zero_costs = self._row_cluster_sizes @ zero_bits
        new_labels = np.empty(len(self._col_clusters), dtype=np.int64)

        for column in range(len(new_labels)):
            start, end = self._matrix.indptr[column:column + 2]
            rows = self._matrix.indices[start:end]
            scores = zero_costs.copy()
            if len(rows):
                groups = self._row_clusters[rows]
                scores += self._matrix.data[start:end] @ edge_delta[groups, :]
            new_labels[column] = np.argmin(scores)

        if np.array_equal(new_labels, self._col_clusters):
            return False
        self._col_clusters = new_labels
        self._col_cluster_sizes = np.bincount(
            new_labels,
            minlength=self.num_col_clusters,
        )
        self._D_non_zero = None
        return True

    def _regroup_self_graph(self):
        """Assign vertices using their incoming and outgoing sparse edges."""
        if not np.array_equal(self._row_clusters, self._col_clusters):
            raise RuntimeError("self-graph row and column labels are inconsistent")

        zero_bits, nonzero_bits = self._code_lengths()
        edge_delta = nonzero_bits - zero_bits
        labels = self._row_clusters
        sizes = self._row_cluster_sizes
        incoming_zero_costs = sizes @ zero_bits
        outgoing_zero_costs = zero_bits @ sizes
        diagonal = np.asarray(self._matrix.diagonal()).ravel()
        new_labels = np.empty(len(labels), dtype=np.int64)

        for vertex, current_group in enumerate(labels):
            scores = incoming_zero_costs + outgoing_zero_costs

            start, end = self._matrix.indptr[vertex:vertex + 2]
            incoming_rows = self._matrix.indices[start:end]
            if len(incoming_rows):
                incoming_groups = labels[incoming_rows]
                scores = scores + \
                    self._matrix.data[start:end] @ edge_delta[incoming_groups, :]

            start, end = self._csr_copy.indptr[vertex:vertex + 2]
            outgoing_columns = self._csr_copy.indices[start:end]
            if len(outgoing_columns):
                outgoing_groups = labels[outgoing_columns]
                scores = scores + \
                    edge_delta[:, outgoing_groups] @ self._csr_copy.data[start:end]

            # Incoming and outgoing calculations both include the diagonal.
            # Replace those two old/new block costs with one new/new cost.
            diagonal_bits = nonzero_bits if diagonal[vertex] else zero_bits
            scores -= diagonal_bits[current_group, :] + \
                diagonal_bits[:, current_group] - np.diag(diagonal_bits)
            new_labels[vertex] = np.argmin(scores)

        if np.array_equal(new_labels, labels):
            return False
        self._row_clusters = new_labels.copy()
        self._col_clusters = new_labels.copy()
        tied_sizes = np.bincount(new_labels, minlength=self.num_row_clusters)
        self._row_cluster_sizes = tied_sizes.copy()
        self._col_cluster_sizes = tied_sizes.copy()
        self._D_non_zero = None
        return True

    @property
    def cost(self):
        """
        returns:(total encoding cost, per-block 0/1s only)
        """
        # col and row
        cost = logstar(self.num_col_clusters) + \
            logstar(self.num_row_clusters)
        # cluster sizes
        cost += self._cluster_size_cost
        cost += int_bits(self.co_cluster_sizes + 1).sum()
        entropy_terms = self._entropy_terms()
        # block cost
        per_block_cost = ceil(entropy_terms.sum())
        cost += per_block_cost
        return cost, per_block_cost

    @property
    def _cluster_size_cost(self):
        """
        Compute the cost of the cluster sizes
        """
        return _rc_cluster_cost(self._row_cluster_sizes) + \
            _rc_cluster_cost(self._col_cluster_sizes)

    def _cluster_entropies(self, orientation="row"):
        """
        Compute the row or column block entropies
        :param orientation: row or col
        """
        entropy_terms = self._entropy_terms()
        if orientation == 'col':
            entropy_sums = np.sum(entropy_terms, axis=0)
            cluster_sizes = self._col_cluster_sizes
        elif orientation == 'row':
            entropy_sums = np.sum(entropy_terms, axis=1)
            cluster_sizes = self._row_cluster_sizes
        elif orientation == 'self':
            if not self._self_graph:
                raise ValueError("self orientation requires a self-graph")
            row_entropies = self._cluster_entropies(orientation="row")
            col_entropies = self._cluster_entropies(orientation="col")
            return row_entropies + col_entropies
        else:
            raise ValueError("orientation must be 'row', 'col', or 'self'")

        return np.divide(
            entropy_sums,
            cluster_sizes,
            out=np.zeros_like(entropy_sums),
            where=np.asarray(cluster_sizes) != 0,
        )

    def max_entropy_cluster(self, orientation="row"):
        """
        Return the value and index of the worst cluster for the given
        orientation

        :param orientation: row or column
        """
        entropies = self._cluster_entropies(orientation=orientation)
        idx = np.argmax(entropies)
        val = entropies[idx]
        return idx, val

    def entropy_of_cluster(self, index, orientation="row"):
        """
        :param index: index of the cluster to check
        :param orientation: row or col
        """
        entropy_terms = self._entropy_terms()
        if orientation == "row":
            size = self._row_cluster_sizes[index]
            entropy = entropy_terms[index, :].sum()
        elif orientation == "col":
            size = self._col_cluster_sizes[index]
            entropy = entropy_terms[:, index].sum()
        elif orientation == "self" and self._self_graph:
            size = self._row_cluster_sizes[index]
            entropy = entropy_terms[index, :].sum() + \
                entropy_terms[:, index].sum()
        else:
            raise ValueError("orientation must be 'row', 'col', or 'self'")
        return entropy / size if size else 0

    def cluster_members(self, index, orientation="row"):
        """
        return the index values that belong to the cluster

        :param index: the index value
        :param orientation: row or column
        """
        if orientation == 'row':
            Q = self._row_clusters
        elif orientation == 'col':
            Q = self._col_clusters
        elif orientation == 'self' and self._self_graph:
            Q = self._row_clusters
        else:
            raise ValueError("orientation must be 'row', 'col', or 'self'")
        return [_ for _, i in enumerate(Q) if i == index]

    @staticmethod
    def _mass_labels(counts, num_clusters):
        """Split sorted masses into non-empty, roughly equal-mass groups."""
        counts = np.asarray(counts, dtype=float).ravel()
        num_items = len(counts)
        if not 1 <= num_clusters <= num_items:
            raise ValueError("cluster count must be between 1 and axis length")
        if num_clusters == 1:
            return [0] * num_items

        sorted_indices = np.argsort(counts, kind="stable")
        if counts.sum() == 0:
            groups = np.array_split(sorted_indices, num_clusters)
        else:
            groups = []
            group_start = 0
            cumulative_mass = np.cumsum(counts[sorted_indices])
            total_mass = cumulative_mass[-1]
            for cluster_index in range(num_clusters - 1):
                target = total_mass * (cluster_index + 1) / num_clusters
                group_end = int(np.searchsorted(cumulative_mass, target, side="left")) + 1
                group_end = max(group_end, group_start + 1)
                group_end = min(group_end, num_items - (num_clusters - cluster_index - 1))
                groups.append(sorted_indices[group_start:group_end])
                group_start = group_end
            groups.append(sorted_indices[group_start:])

        labels = np.empty(num_items, dtype=int)
        for cluster_index, members in enumerate(groups):
            labels[members] = cluster_index
        return labels.tolist()

    def initialize_clusters(self, num_row_clusters=1, num_col_clusters=1):
        """Initialize labels using the MATLAB package's equal-mass heuristic."""
        row_mass = np.asarray(self._matrix.sum(axis=1)).ravel()
        col_mass = np.asarray(self._matrix.sum(axis=0)).ravel()

        if self._self_graph:
            if num_row_clusters != num_col_clusters:
                raise ValueError("self-graphs require equal row and column cluster counts")
            labels = self._mass_labels(row_mass + col_mass, num_row_clusters)
            self._row_clusters = np.asarray(labels, dtype=np.int64)
            self._col_clusters = np.asarray(labels, dtype=np.int64)
        else:
            self._row_clusters = np.asarray(
                self._mass_labels(row_mass, num_row_clusters),
                dtype=np.int64,
            )
            self._col_clusters = np.asarray(
                self._mass_labels(col_mass, num_col_clusters),
                dtype=np.int64,
            )

        self._row_cluster_sizes = np.bincount(
            self._row_clusters,
            minlength=num_row_clusters,
        )
        self._col_cluster_sizes = np.bincount(
            self._col_clusters,
            minlength=num_col_clusters,
        )
        self._D_non_zero = None

    def hstack_dnz(self):
        """
        Add a column for new counts
        """
        self._D_non_zero = np.pad(self.D_non_zero, ((0, 0), (0, 1)))
        self._col_cluster_sizes = np.append(self._col_cluster_sizes, 0)

    def vstack_dnz(self):
        """
        Add a row for new counts
        """
        self._D_non_zero = np.pad(self.D_non_zero, ((0, 1), (0, 0)))
        self._row_cluster_sizes = np.append(self._row_cluster_sizes, 0)

    @property
    def transformed_matrix(self):
        """
        return seriated matrix
        """
        cx = Counter(self.col_clusters)
        idx_x = []
        for cluster_id, _ in cx.most_common():
            idx_x += self.cluster_members(cluster_id, orientation="col")
        cy = Counter(self.row_clusters)
        idx_y = []
        for cluster_id, _ in cy.most_common():
            idx_y += self.cluster_members(cluster_id, orientation="row")
        # this index trick may depend on the type
        return self._matrix[:, idx_x][idx_y]

    def update_col_cluster(self, index, new_col_cluster):
        """
        Update a cluster index
        :param index: the index to update
        :param new_col_cluster: the new col cluster
        """
        old_col_cluster = self._col_clusters[index]
        if old_col_cluster == new_col_cluster:
            return
        if not 0 <= new_col_cluster < self.num_col_clusters:
            raise ValueError("column cluster index out of range")

        start, end = self._matrix.indptr[index:index + 2]
        rows = self._matrix.indices[start:end]
        nonzeros_by_cluster = np.bincount(
            self._row_clusters[rows],
            weights=self._matrix.data[start:end],
            minlength=self.num_row_clusters,
        )
        block_counts = self.D_non_zero
        block_counts[:, old_col_cluster] -= nonzeros_by_cluster
        block_counts[:, new_col_cluster] += nonzeros_by_cluster

        self._col_clusters[index] = new_col_cluster
        self._col_cluster_sizes[old_col_cluster] -= 1
        self._col_cluster_sizes[new_col_cluster] += 1

    def update_row_cluster(self, index, new_row_cluster):
        """
        Update a cluster index
        :param index: the index to update
        :param new_row_cluster: the new row cluster
        """
        old_row_cluster = self._row_clusters[index]
        if old_row_cluster == new_row_cluster:
            return
        if not 0 <= new_row_cluster < self.num_row_clusters:
            raise ValueError("row cluster index out of range")

        start, end = self._csr_copy.indptr[index:index + 2]
        columns = self._csr_copy.indices[start:end]
        nonzeros_by_cluster = np.bincount(
            self._col_clusters[columns],
            weights=self._csr_copy.data[start:end],
            minlength=self.num_col_clusters,
        )
        block_counts = self.D_non_zero
        block_counts[old_row_cluster, :] -= nonzeros_by_cluster
        block_counts[new_row_cluster, :] += nonzeros_by_cluster
        self._row_clusters[index] = new_row_cluster
        self._row_cluster_sizes[old_row_cluster] -= 1
        self._row_cluster_sizes[new_row_cluster] += 1

    def update_self_graph_cluster(self, index, new_cluster):
        """Move a vertex on both axes while keeping a self-graph partition tied."""
        if not self._self_graph:
            raise ValueError("paired cluster updates require a self-graph")
        if self._row_clusters[index] != self._col_clusters[index]:
            raise RuntimeError("self-graph row and column labels are inconsistent")
        self.update_col_cluster(index, new_cluster)
        self.update_row_cluster(index, new_cluster)
