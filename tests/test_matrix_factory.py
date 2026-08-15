"""Tests for synthetic matrix generation."""

import numpy as np
import pytest

from cross_associations.matrix_factory import generate_matrix


def test_generate_matrix_preserves_rectangular_shape_and_patch_mass():
    np.random.seed(7)

    matrix = generate_matrix(6, 4, noise=0, num_patches=2)

    assert matrix.shape == (4, 6)
    assert matrix.sum() == 12
    assert set(np.unique(matrix)) == {0, 1}


def test_generate_matrix_noise_extremes():
    assert not generate_matrix(3, 2, noise=0).any()
    assert generate_matrix(3, 2, noise=1).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_cols": 0, "num_rows": 2},
        {"num_cols": 2, "num_rows": 0},
        {"num_cols": 2, "num_rows": 2, "noise": -0.1},
        {"num_cols": 2, "num_rows": 2, "noise": 1.1},
        {"num_cols": 2, "num_rows": 2, "num_patches": 3},
    ],
)
def test_generate_matrix_rejects_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        generate_matrix(**kwargs)
