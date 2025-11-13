import numpy as np
from numpy import linalg

def richardson(grid_y, prev_grid_y):
    diff = np.zeros(grid_y.shape)
    for i in range(prev_grid_y.shape[0]):
        diff[2 * i] = prev_grid_y[i]
        if i != (prev_grid_y.shape[0] - 1):
            diff[2 * i + 1] = (prev_grid_y[i + 1] + prev_grid_y[i]) / 2

    diff = (grid_y - diff) / 3
    return diff

def grid_method(p, q, r, f, a, b, alpha, beta, alpha1, alpha2, beta1, beta2, eps):
    norm = eps + 1
    n = 10
    grid_x = np.zeros(n + 1)
    grid_y = np.zeros(n + 1)
    prev_grid_y = []
    steps = []
    accuracies = []

    while norm >= eps:
        h = (b - a) / n
        grid_x = np.zeros(n + 1)
        grid_y = np.zeros(n + 1)
        s_t = np.zeros((n + 1, 2))
        for i in range(n + 1):
            x_i = a + i * h
            grid_x[i] = x_i

            if i == 0:
                a_i = 0
                b_i = h * alpha1 + alpha2
                c_i = alpha2
                g_i = -h * alpha
            elif i == n:
                a_i = beta2
                b_i = h * beta1 + beta2
                c_i = 0
                g_i = -h * beta
            else:
                a_i = -p(x_i) - q(x_i) * h / 2
                c_i = -p(x_i) + q(x_i) * h / 2
                b_i = a_i + c_i - h ** 2 * r(x_i)
                g_i = h ** 2 * f(x_i)

            if i == 0:
                s = c_i / b_i
                t = -g_i / b_i
            else:
                prev_s, prev_t = s_t[i - 1]
                s = c_i / (b_i - a_i * prev_s)
                t = (a_i * prev_t - g_i) / (b_i - a_i * prev_s)

            s_t[i] = [s, t]

        y = 0
        for i in range(n, -1, -1):
            s, t = s_t[i]
            y = s * y + t
            grid_y[i] = y

        if len(prev_grid_y) > 0:
            diff = richardson(grid_y, prev_grid_y)
            grid_y = grid_y + diff
            norm = linalg.norm(diff, ord = np.inf)
            steps.append(n)
            accuracies.append(norm)
        prev_grid_y = grid_y
        n *= 2

    return grid_x, grid_y, (steps, accuracies)
