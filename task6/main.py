from math import sin, log, exp
from matplotlib import pyplot as plt
from task6.boundary_problem_grid import grid_method

def main():
    """
    Вид уравнения:
    -p(x) * y'' + q(x) * y' + r(x) * y = f
    Граничные условия:
    alpha1 * y(a) - alpha2 * y'(a) = alpha
    beta1 * y(b) + beta2 * y'(b) = beta
    |alpha1| + |alpha2| != 0, alpha1 * alpha2 >= 0
    |beta1| + |beta2| != 0, beta1 * beta2 >= 0
    """

    answer1 = grid_method(
        p = lambda x: 1 / (x - 3),
        q = lambda x: 1 + x / 2,
        r = lambda x: exp(x / 2),
        f = lambda x: 2 - x,
        a = -1,
        b = 1,
        alpha1 = 1,
        alpha2 = 0,
        alpha = 0,
        beta1 = 1,
        beta2 = 0,
        beta = 0,
        eps = 1e-6
    )
    plt.plot(answer1[0], answer1[1])
    plt.show()
    plt.plot(answer1[2][0], answer1[2][1])
    plt.yscale("log")
    plt.xscale("log")
    plt.show()

    answer2 = grid_method(
        p = lambda x: 1 / (x + 3),
        q = lambda x: -x,
        r = lambda x: log(2 + x),
        f = lambda x: 1 - x / 2,
        a = -1,
        b = 1,
        alpha1 = 0,
        alpha2 = -1,
        alpha = 0,
        beta1 = 1 / 2,
        beta2 = 1,
        beta = 0,
        eps = 1e-6
    )
    plt.plot(answer2[0], answer2[1])
    plt.show()
    plt.plot(answer2[2][0], answer2[2][1])
    plt.yscale("log")
    plt.xscale("log")
    plt.show()

    answer3 = grid_method(
        p = lambda x: -(x - 2) / (x + 2),
        q = lambda x: x,
        r = lambda x: 1 - sin(x),
        f = lambda x: x ** 2,
        a = -1,
        b = 1,
        alpha1 = 1,
        alpha2 = 0,
        alpha = 0,
        beta1 = 1,
        beta2 = 0,
        beta = 0,
        eps = 1e-6
    )
    plt.plot(answer3[0], answer3[1])
    plt.show()
    plt.plot(answer3[2][0], answer3[2][1])
    plt.yscale("log")
    plt.xscale("log")
    plt.show()

if __name__ == "__main__":
    main()