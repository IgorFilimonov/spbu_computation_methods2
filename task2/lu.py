import numpy as np
from numpy import linalg

def backward_substitution(matrix, b):
    size = matrix.shape[0]
    x = np.zeros(size)
    for i in range (size - 1, -1, -1):
        curr = b[i][0]
        for j in range (i + 1, size):
            curr -= matrix[i][j] * x[j]
        x[i] = curr / matrix[i][i]
    return [[elem] for elem in x]

def forward_substitution(matrix, b):
    size = matrix.shape[0]
    x = np.zeros(size)
    for i in range (size):
        curr = b[i][0]
        for j in range(i):
            curr -= matrix[i][j] * x[j]
        x[i] = curr / matrix[i][i]
    return [[elem] for elem in x]

def get_mk(prev_a, k):
    size = prev_a.shape[0]
    new_mk = np.eye(size)
    for i in range(k, size):
        new_mk[i, k - 1] = -prev_a[i, k - 1] / prev_a[k - 1, k - 1]
    return new_mk

def lu(matrix, b):
    u = matrix
    l = np.eye(matrix.shape[0])

    for k in range(1, matrix.shape[0]):
        curr_mk = get_mk(u, k)
        u = curr_mk @ u
        l = l @ linalg.inv(curr_mk)

    y = forward_substitution(l, b)
    x = backward_substitution(u, y)

    return x, l, u