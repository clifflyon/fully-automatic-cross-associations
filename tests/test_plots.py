"""Tests for plotting helpers using a headless backend."""

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.sparse import csc_matrix

from cross_associations.matrix import Matrix
from cross_associations.plots import (
    get_density,
    plot_shaded,
    plot_spy,
    plot_spy_original,
)


def test_get_density_for_selected_block():
    matrix = csc_matrix(np.array([[1, 0], [1, 1]])).asformat("dok")

    density = get_density(matrix, [0, 1], [0, 0], 0, 0)

    assert density == 1.0


def test_get_density_rejects_empty_block():
    matrix = csc_matrix(np.eye(2)).asformat("dok")

    with pytest.raises(AssertionError):
        get_density(matrix, [0, 0], [0, 0], 1, 0)


def test_spy_plots_close_headless_figures():
    matrix = Matrix(csc_matrix(np.eye(3)))

    transformed = plot_spy(matrix)
    original = plot_spy_original(matrix)

    assert transformed.number not in plt.get_fignums()
    assert original.number not in plt.get_fignums()


def test_shaded_plot_uses_cluster_sizes_as_rectangle_dimensions():
    matrix = Matrix(csc_matrix(np.eye(3)))
    matrix.cost
    matrix.hstack_dnz()
    matrix.update_col_cluster(0, 1)
    matrix.vstack_dnz()
    matrix.update_row_cluster(0, 1)
    matrix.defrag_clusters()

    figure = plot_shaded(matrix)
    rectangles = figure.axes[0].patches

    assert len(rectangles) == 4
    assert sorted({rectangle.get_width() for rectangle in rectangles}) == [1.0, 2.0]
    assert sorted({rectangle.get_height() for rectangle in rectangles}) == [1.0, 2.0]
    assert figure.number not in plt.get_fignums()
