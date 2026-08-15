# Fully-Automatic Cross Associations

Python implementation of this [paper](https://pdfs.semanticscholar.org/da59/d7d674b6b20f9078b676b262d2a649bf59dc.pdf).

## Getting Started

Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/), then run:

```sh
uv run cross-associations NCP
```

[`uv`](https://docs.astral.sh/uv/) creates the virtual environment, installs the
locked dependencies, and runs the project. Replace `NCP` with another bundled
dataset, such as `CP`, `PureZipf`, or `NoisyZipf`. Use `--no-plot` when running
without a graphical display.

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

## Testing

```sh
uv run pytest
```

## TODO

- [x] Handle self-graphs
- [ ] More tests
- [ ] Heuristic initialization
- [X] Test all the data from the paper

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

* I always thought this was an elegant paper.
