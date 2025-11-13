from math import log, exp
import matplotlib.pyplot as plt
import numpy as np
from task7.boundary_problem2 import ritz, collocation_method
import scipy

COLORS = ['b', 'g', 'r', 'c', 'm', 'y', 'k']

def get_basis_vector1(n):
    return lambda x: (1 - x ** 2) ** 2 * scipy.special.eval_jacobi(n - 3, 2, 2, x)

def get_basis_vector2(n):
    return lambda x: (1 - x ** 2) * scipy.special.eval_jacobi(n, 1, 1, x)

def main():
    for i in range(5):
        n = 2 * i + 4
        basis = [get_basis_vector1(i) for i in range(3, n)]
        basis.insert(0, lambda x: x ** 3 - 3 * x + 2)
        basis.insert(0, lambda x: x ** 2 + 2 * x - 11)

        answer_ritz = ritz(
            p = lambda x: 1 / (x + 3),
            q = lambda x: -x,
            r = lambda x: log(2 + x),
            f = lambda x: 1 - x / 2,
            a = -1,
            b = 1,
            basis = basis
        )
        ritz_xs = np.linspace(-1, 1, 100)
        ritz_ys = []
        for x in ritz_xs:
            ritz_ys.append(answer_ritz(x))
        plt.subplot(1, 2, 1)
        plt.plot(ritz_xs, ritz_ys, color = COLORS[i], label = f"n = {n}")

        answer_collocation = collocation_method(
            p = lambda x: 1 / (x + 3),
            q = lambda x: -x,
            r = lambda x: log(2 + x),
            f = lambda x: 1 - x / 2,
            basis = basis
        )
        collocation_xs = np.linspace(-1, 1, 100)
        collocation_ys = []
        for x in collocation_xs:
            collocation_ys.append(answer_collocation(x))
        plt.subplot(1, 2, 2)
        plt.plot(collocation_xs, collocation_ys, color = COLORS[i], label = f"n = {n - 1}")
    plt.legend()
    plt.show()

    for i in range(1, 6):
        n = 2 * i + 1
        basis = [get_basis_vector2(i) for i in range(n)]

        answer_ritz = ritz(
            p = lambda x: 1 / (x - 3),
            q = lambda x: 1 + x / 2,
            r = lambda x: exp(x / 2),
            f = lambda x: 2 - x,
            a = -1,
            b = 1,
            basis = basis
        )
        ritz_xs = np.linspace(-1, 1, 100)
        ritz_ys = []
        for x in ritz_xs:
            ritz_ys.append(answer_ritz(x))
        plt.subplot(1, 2, 1)
        plt.plot(ritz_xs, ritz_ys, color = COLORS[i], label = f"n = {n}")

        answer_collocation = collocation_method(
            p = lambda x: 1 / (x - 3),
            q = lambda x: 1 + x / 2,
            r = lambda x: exp(x / 2),
            f = lambda x: 2 - x,
            basis = basis
        )
        collocation_xs = np.linspace(-1, 1, 100)
        collocation_ys = []
        for x in collocation_xs:
            collocation_ys.append(answer_collocation(x))
        plt.subplot(1, 2, 2)
        plt.plot(collocation_xs, collocation_ys, color = COLORS[i], label = f"n = {n}")
    plt.legend()
    plt.show()

    for i in range(1, 6):
        n = 2 * i + 1
        basis = [get_basis_vector2(i) for i in range(n)]

        answer_ritz = ritz(
            p = lambda x: (4 - x) / (5 - 2 * x),
            q = lambda x: (1 - x) / 2,
            r = lambda x: log(3 + x) / 2,
            f = lambda x: 1 + x / 3,
            a = -1,
            b = 1,
            basis = basis
        )
        ritz_xs = np.linspace(-1, 1, 100)
        ritz_ys = []
        for x in ritz_xs:
            ritz_ys.append(answer_ritz(x))
        plt.subplot(1, 2, 1)
        plt.plot(ritz_xs, ritz_ys, color = COLORS[i], label = f"n = {n}")

        answer_collocation = collocation_method(
            p = lambda x: (4 - x) / (5 - 2 * x),
            q = lambda x: (1 - x) / 2,
            r = lambda x: log(3 + x) / 2,
            f = lambda x: 1 + x / 3,
            basis = basis
        )
        collocation_xs = np.linspace(-1, 1, 100)
        collocation_ys = []
        for x in collocation_xs:
            collocation_ys.append(answer_collocation(x))
        plt.subplot(1, 2, 2)
        plt.plot(collocation_xs, collocation_ys, color = COLORS[i], label = f"n = {n}")
    plt.legend()
    plt.show()

if __name__ == "__main__":
    main()