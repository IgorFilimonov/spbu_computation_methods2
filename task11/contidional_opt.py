import time
from scipy.optimize import minimize
import numpy as np

def get_penalty_function(phis, psis, p):
    h_phi = lambda x: sum(max(0, phi(x)) ** p for phi in phis)
    h_psi = lambda x: sum(abs(psi(x)) for psi in psis)
    return lambda x: h_phi(x) + h_psi(x)

def penalty(f, phis, psis, x_0, alpha, coef, eps):
    start = time.time()
    penalty_function = get_penalty_function(phis, psis, 2)
    counter = 0

    while alpha * penalty_function(x_0) >= eps:
        theta = lambda x: f(x) + alpha * penalty_function(x)
        x_0 = minimize(theta, x_0).x

        counter += 1
        alpha *= coef

    return x_0, counter, time.time() - start


def get_barrier_value(value):
    if value == 0:
        return float('inf')
    return -1 / value


def barrier(f, phis, x_0, mu, coef, eps):
    start = time.time()
    barrier_function = lambda x: sum(get_barrier_value(phi(x)) for phi in phis)
    counter = 0

    while mu * barrier_function(x_0) >= eps:
        theta = lambda x: f(x) + mu * barrier_function(x)
        x_min = minimize(theta, x_0).x

        for phi in phis:
            if phi(x_min) > 0:
                return x_0, counter, time.time() - start

        x_0 = x_min

        counter += 1
        mu *= coef

    return x_0, counter, time.time() - start


def get_square(x):
    return sum(np.power(x, 2))


def get_projection(values):
    return np.array([max(value, 0) for value in values])


def get_modified_lagrange(f, phis, a, x, l):
    values = np.array([phi(x) for phi in phis])
    lambda_plus_values = get_projection(l + a * values)
    return f(x) + 1 / (2 * a) * get_square(lambda_plus_values) - 1 / (2 * a) * get_square(l)


def modified_lagrange(f, phis, x_0, alpha, l_0, a, eps):
    start = time.time()
    theta = lambda x, x_k, l_k: 1 / 2 * get_square(x - x_k) + alpha * get_modified_lagrange(f, phis, a, x, l_k)
    counter = 0
    x_prev = x_0 + 1

    while np.sum(np.abs(x_0 - x_prev)) >= eps:
        theta_prev = lambda x: theta(x, x_0, l_0)
        x_prev = x_0
        x_0 = minimize(theta_prev, x_0).x

        values = np.array([phi(x_0) for phi in phis])
        l_0 = get_projection(l_0 + a * values)
        counter += 1

    return x_0, counter, time.time() - start