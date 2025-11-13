import math
import numpy as np
from task2.lu import backward_substitution

def get_rotation_matrix(matrix, i, j):
    cos = matrix[i][i] / (math.sqrt(matrix[i][i] ** 2 + matrix[j][i] ** 2))
    sin = -matrix[j][i] / (math.sqrt(matrix[i][i] ** 2 + matrix[j][i] ** 2))

    t = np.eye(matrix.shape[0])
    t[i][i] = cos
    t[j][j] = cos
    t[i][j] = -sin
    t[j][i] = sin

    return t

def qr(matrix, b):
    size = matrix.shape[0]
    q = np.eye(size)
    r = matrix

    for i in range(size - 1):
        for j in range(i + 1, size):
            t = get_rotation_matrix(r, i, j)
            r = t @ r
            q = q @ t.T

    y = q.T @ b
    x = backward_substitution(r, y)

    return x, q, r