"""
generate test matrices for cross-associations
"""

import numpy as np


def generate_matrix(num_cols, num_rows, noise=0, num_patches=0):
    """
    Generate a matrix for testing
    :param num_cols: number of columns
    :param num_rows: number of rows
    :param noise: random noise, in (0, 1)
    :param num_patches: how many "patches" to add
    """
    if num_cols < 1 or num_rows < 1:
        raise ValueError("matrix dimensions must be positive")
    if not 0 <= noise <= 1:
        raise ValueError("noise must be between 0 and 1")
    if not 0 <= num_patches <= min(num_cols, num_rows):
        raise ValueError("num_patches must fit on both matrix axes")

    random_matrix = np.random.binomial(1, noise, size=(num_rows, num_cols))

    if num_patches:
        row_groups = np.array_split(np.arange(num_rows), num_patches)
        col_groups = np.array_split(np.arange(num_cols), num_patches)
        for rows, columns in zip(row_groups, col_groups):
            random_matrix[np.ix_(rows, columns)] = 1

    # Shuffle both axes independently while preserving the requested shape.
    np.random.shuffle(random_matrix)
    transposed = random_matrix.transpose()
    np.random.shuffle(transposed)

    return transposed.transpose()
