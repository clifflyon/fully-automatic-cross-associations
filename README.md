# Fully-Automatic Cross-Associations

A Python implementation of Chakrabarti, Papadimitriou, Modha, and
Faloutsos's [Fully Automatic Cross-Associations](https://www.cs.cmu.edu/~christos/PUBLICATIONS/kdd04-cross-assoc.pdf).
It finds row and column groups in a sparse binary matrix using a minimum
description length objective, including the number of groups.

## Getting started

Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/), then run:

```sh
uv run cross-associations NCP
```

[`uv`](https://docs.astral.sh/uv/) creates the virtual environment, installs the
locked dependencies, and runs the project. There is no separate activation or
installation step.

Replace `NCP` with another bundled dataset, such as `CP`, `PureZipf`, or
`NoisyZipf`. Use `--no-plot` when running without a graphical display:

```sh
uv run cross-associations CP --no-plot
```

See every available dataset and command-line option with:

```sh
uv run cross-associations --help
```

## Self-graphs

For a square adjacency matrix whose rows and columns represent the same vertex
set, construct `Matrix` with `self_graph=True`. The search then maintains one
shared partition: row and column cluster labels remain identical, and each
vertex move accounts for its incoming and outgoing edges.

```python
from scipy.sparse import csc_matrix

from cross_associations.cluster_search import ClusterSearch
from cross_associations.matrix import Matrix

adjacency = csc_matrix(...)  # A square binary adjacency matrix.
matrix = Matrix(adjacency, self_graph=True)
result = ClusterSearch(matrix).run(show_plot=False)

print(result.row_clusters)  # Equal to result.col_clusters.
```

Directed self-graphs are supported; the matrix need not be symmetric.

## Initialization heuristics

The default follows the paper's fully automatic search: start with one row and
one column group, split the maximum-entropy group, and seed the new group with
members whose removal lowers entropy. That behavior requires no parameters.

For experimentation, the later MATLAB package's separate equal-edge-mass
initializer is also available as an optional warm start:

```python
search = ClusterSearch(
    Matrix(adjacency),
    initial_row_clusters=2,
    initial_col_clusters=3,
)
result = search.run(show_plot=False)
```

Rows and columns are ordered by nonzero mass and divided into non-empty groups
with roughly equal mass. Self-graphs require equal initial row and column
cluster counts.

## Testing

```sh
uv run pytest
```

The pytest suite treats warnings as errors, measures branch coverage, and
enforces at least 95% project coverage. It also verifies that every bundled
paper dataset loads as a binary sparse matrix.

## Performance

The regrouping kernel works from sparse sufficient statistics: CSR/CSC edge
indices, cluster sizes, block nonzero counts, and precomputed block code
lengths. It never materializes a dense row, column, or matrix. For a matrix
`D`, the paper gives one complete ReGroup operation complexity of
`O(nnz(D) * (k + l) * I)`, where `k` and `l` are the row and column cluster
counts and `I` is the number of alternating assignment iterations.

Run the repeatable kernel benchmark with:

```sh
uv run python benchmarks/benchmark_regroup.py
```

Its defaults exercise a 10,000 by 10,000 matrix containing 100,000 nonzeros
and report median edge throughput. Timing is intentionally kept out of pytest
because fixed wall-clock thresholds are unreliable across machines.

## License

This project is licensed under the MIT License; see [LICENSE](LICENSE).

## Acknowledgments

I always thought this was an elegant paper.
