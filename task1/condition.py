from numpy import linalg
import numpy as np

def spectral(matrix):
    return linalg.norm(matrix) * linalg.norm(linalg.inv(matrix))

def volume(matrix):
    det = linalg.det(matrix)
    row_norms = linalg.norm(matrix, axis=1)
    return np.prod(row_norms) / abs(det)

def angle(matrix):
    inverse = linalg.inv(matrix)
    row_norms = linalg.norm(matrix, axis=1)
    column_norms = linalg.norm(inverse, axis=0)
    return np.max(np.multiply(row_norms, column_norms))