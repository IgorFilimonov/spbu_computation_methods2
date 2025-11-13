import math
import numpy as np
from numpy import linalg

def power_method(matrix, eps):
    eigenvector = np.random.rand(matrix.shape[1])
    eigenvalue = 0
    diff = eps + 1
    counter = 0
    while abs(diff) >= eps:
        prev_eigenvalue = eigenvalue
        prev_eigenvector = eigenvector

        eigenvector = matrix @ eigenvector
        eigenvalue = math.sqrt(np.dot(eigenvector, eigenvector) / np.dot(prev_eigenvector, prev_eigenvector))
        if linalg.norm(eigenvector) > 100:
            eigenvector /= linalg.norm(eigenvector)

        diff = eigenvalue - prev_eigenvalue
        counter += 1

    return eigenvalue, eigenvector, counter

def dot_product_method(matrix, eps):
    eigenvector = np.random.rand(matrix.shape[1])
    second_eigenvector = np.random.rand(matrix.shape[1])
    eigenvalue = 0
    diff = eps + 1
    counter = 0
    while abs(diff) >= eps:
        prev_eigenvalue = eigenvalue
        prev_eigenvector = eigenvector

        eigenvector = matrix @ eigenvector
        eigenvalue = np.dot(eigenvector, second_eigenvector) / np.dot(prev_eigenvector, second_eigenvector)
        if linalg.norm(eigenvector) > 100:
            eigenvector /= linalg.norm(eigenvector)

        second_eigenvector = matrix.T @ second_eigenvector
        if linalg.norm(second_eigenvector) > 100:
            second_eigenvector /= linalg.norm(second_eigenvector)

        diff = eigenvalue - prev_eigenvalue
        counter += 1

    return eigenvalue, eigenvector, counter
