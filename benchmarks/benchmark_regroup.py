"""Benchmark the sparse ReGroup kernel without imposing timing assertions."""

import argparse
from statistics import median
from time import perf_counter

import numpy as np
from scipy import sparse

from cross_associations.matrix import Matrix


def generate_sparse_binary_matrix(rows, columns, nonzeros, seed):
    """Return a reproducible sparse binary matrix with unique coordinates."""
    population = rows * columns
    if not 0 <= nonzeros <= population:
        raise ValueError("nonzeros must fit within the matrix")
    generator = np.random.default_rng(seed)
    positions = generator.choice(population, size=nonzeros, replace=False)
    row_indices, column_indices = np.divmod(positions, columns)
    return sparse.csc_matrix(
        (np.ones(nonzeros, dtype=np.uint8), (row_indices, column_indices)),
        shape=(rows, columns),
    )


def benchmark(args):
    """Run repeated row/column or tied self-graph assignment sweeps."""
    if args.self_graph and args.rows != args.columns:
        raise ValueError("a self-graph benchmark must be square")

    data = generate_sparse_binary_matrix(
        args.rows,
        args.columns,
        args.nonzeros,
        args.seed,
    )
    matrix = Matrix(data, self_graph=args.self_graph)
    matrix.initialize_clusters(args.clusters, args.clusters)
    initial_clusters = matrix.cluster_snapshot()
    durations = []

    for _ in range(args.repeat):
        matrix.restore_clusters(initial_clusters)
        _ = matrix.D_non_zero
        started = perf_counter()
        if args.self_graph:
            matrix.regroup("self")
        else:
            matrix.regroup("row")
            matrix.regroup("col")
        _ = matrix.D_non_zero
        durations.append(perf_counter() - started)

    elapsed = median(durations)
    print(
        f"shape={data.shape} nnz={data.nnz:,} clusters={args.clusters} "
        f"median={elapsed:.3f}s throughput={data.nnz / elapsed:,.0f} edges/s"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=10_000)
    parser.add_argument("--columns", type=int, default=10_000)
    parser.add_argument("--nonzeros", type=int, default=100_000)
    parser.add_argument("--clusters", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self-graph", action="store_true")
    args = parser.parse_args(argv)
    benchmark(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
