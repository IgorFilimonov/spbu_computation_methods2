import numpy as np
from numpy import linalg
import numdifftools
import scipy

def diff(f, n = 1):
    return numdifftools.Derivative(f, 1e-2, n = n)

def scalar_product(f, g, a, b):
    return scipy.integrate.quad(lambda x: f(x) * g(x), a, b)[0]

def ritz(p, q, r, f, a, b, basis):
    n = len(basis)
    matrix = np.zeros((n, n))
    vector = np.zeros(n)
    for i in range(n):
        for j in range(n):
            l_ij = lambda x: (-p(x) * diff(basis[j], 2)(x) + q(x) * diff(basis[j])(x) + r(x) * basis[j](x))
            matrix[i, j] = scalar_product(l_ij, basis[i], a, b)
        vector[i] = scalar_product(f, basis[i], a, b)

    coeffs = linalg.solve(matrix, vector)

    return lambda x: sum(coeffs[i] * basis[i](x) for i in range(n))

def collocation_method(p, q, r, f, basis):
    n = len(basis)
    points = [np.cos((2 * i - 1) / (2 * n) * np.pi) for i in range(1, n + 1)]
    matrix = np.zeros((n, n))
    vector = np.zeros(n)

    for i in range(n):
        for j in range(n):
            l_ij = lambda x: (-p(x) * diff(basis[j], 2)(x) + q(x) * diff(basis[j])(x) + r(x) * basis[j](x))
            matrix[i, j] = l_ij(points[i])
        vector[i] = f(points[i])

    coeffs = linalg.solve(matrix, vector)

    return lambda x: sum(coeffs[i] * basis[i](x) for i in range(n))