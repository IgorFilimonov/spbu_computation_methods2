import numpy as np
from numpy import linalg

def is_diagonally_dominant(matrix):
    abs_matrix = np.abs(matrix)
    for i in range(matrix.shape[0]):
        if 2 * abs_matrix[i][i] < np.sum(abs_matrix[i, :]):
            return False
    return True

def is_positive_definite(matrix):
    return np.all(linalg.eigvals(matrix) > 0)

def convert_diagonally_dominant(matrix, b):
    bb = np.zeros(matrix.shape)
    c = np.zeros((matrix.shape[1], 1))

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            bb[i][j] = 0 if i == j else -matrix[i][j] / matrix[i][i]
        c[i][0] = b[i][0] / matrix[i][i]

    return bb, c

def convert_positive_definite(matrix, b):
    eigvals = linalg.eigvals(matrix)
    minimum, maximum = (min(eigvals), max(eigvals))
    alpha = 2 / (maximum + minimum)

    bb = np.eye(matrix.shape[0]) - alpha * matrix
    c = alpha * b
    return bb, c

def simple_iteration(matrix, b, eps):
    if is_diagonally_dominant(matrix):
        bb, c = convert_diagonally_dominant(matrix, b)
    elif is_positive_definite(matrix):
        bb, c = convert_positive_definite(matrix, b)
    else:
        raise ValueError

    return simple_iteration_algo(bb, c, eps)

def simple_iteration_algo(bb, c, eps):
    norm_bb = linalg.norm(bb)
    x = c
    diff = eps + 1
    counter = 0

    while abs(diff) >= eps:
        prev_x = x
        x = bb @ x + c
        diff = norm_bb / (1 - norm_bb) * linalg.norm(x - prev_x)
        counter += 1

    return x, counter

def seidel(matrix, b, eps):
    d = np.tril(np.triu(matrix))
    l = np.tril(matrix) - d
    r = np.triu(matrix) - d
    dl = linalg.inv(d + l)
    bb = (-dl) @ r
    c = dl @ b
    return simple_iteration_algo(bb, c, eps)
