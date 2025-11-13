import numpy as np
import math

def get_nondiag_elements_sum(a):
    sum = 0
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            if i != j:
                sum += a[i][j] ** 2

    return sum

def get_rotation_matrix(matrix, i, j):
    y = matrix[i][i] - matrix[j][j]
    if y == 0:
        cos = 1 / math.sqrt(2)
        sin = 1 / math.sqrt(2)
    else:
        x = -2 * matrix[i][j]
        cos = math.sqrt(1 / 2 * (1 + abs(y) / math.sqrt(x ** 2 + y ** 2)))
        sin = np.sign(x * y) * abs(x) / (2 * cos * math.sqrt(x ** 2 + y ** 2))

    t = np.eye(matrix.shape[0])
    t[i][i] = cos
    t[j][j] = cos
    t[i][j] = -sin
    t[j][i] = sin

    return t

def get_gershgorin_radii(matrix):
    radii = np.zeros(matrix.shape[0])
    for i in range(matrix.shape[0]):
        sum = 0
        for j in range(matrix.shape[1]):
            sum += abs(matrix[i][j]) if i != j else 0
        radii[i] = sum
    return radii

def should_jacobi_be_stopped(matrix, eps):
    return np.all(get_gershgorin_radii(matrix) < eps)

def jacobi(matrix, strategy, eps):
    counter = 0

    while not should_jacobi_be_stopped(matrix, eps):
        i, j = strategy(matrix)
        t = get_rotation_matrix(matrix, i, j)
        matrix = t @ matrix @ t.T
        counter += 1

    eigenvalues = np.diag(matrix)
    return eigenvalues, counter

def get_max_nondiag_element(matrix):
    max = abs(matrix[0][1])
    max_i = 0
    max_j = 1
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if i != j and abs(matrix[i][j]) > max:
                max = abs(matrix[i][j])
                max_i = i
                max_j = j
    return max_i, max_j

def get_optimal_element(matrix):
    max_i = 0
    max = -1
    for i in range(matrix.shape[0]):
        sum = 0
        for j in range(matrix.shape[1]):
            if i != j:
                sum += matrix[i][j] ** 2
        if (sum > max):
            max = sum
            max_i = i

    max = -1
    max_j = 0
    for j in range(matrix.shape[1]):
        if abs(matrix[max_i][j]) > max and max_i != j:
            max = abs(matrix[max_i][j])
            max_j = j

    return max_i, max_j

def check_eigenvalues(eigenvalues, matrix):
    radii = get_gershgorin_radii(matrix)
    circles = [(matrix[i, i] - radii[i], matrix[i, i] + radii[i]) for i in range(matrix.shape[0])]
    counter = 0
    for value in eigenvalues:
        for start, end in circles:
            if start <= value <= end:
                counter += 1
                break
    return counter == eigenvalues.shape[0]