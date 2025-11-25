import numpy as np
from task3.iterative_methods import seidel

def get_a_and_f(f, mu, lx, ly, n):
    a = np.zeros(((n - 1) ** 2, (n - 1) ** 2))
    big_f = np.zeros(((n - 1) ** 2, 1))
    hx = lx / n
    hy = ly / n
    for i in range(a.shape[0]):
        a[i][i] = 2 / hx ** 2 + 2 / hy ** 2
        xi = (i / (n - 1) + 1) * hx
        yi = (i % (n - 1) + 1) * hy
        big_f[i][0] = f(xi, yi)
        c_index = i % (n - 1)
        if c_index - 1 >= 0: # u[i, j - 1]
            a[i][i - 1] = -1 / hy ** 2
        else:
            big_f[i][0] += mu(xi, yi - hy) / hy ** 2
        if c_index + 1 < n - 1: #u[i, j + 1]
            a[i][i + 1] = -1 / hy ** 2
        else:
            big_f[i][0] += mu(xi, yi + hy) / hy ** 2

        if i - n + 1 >= 0: #u[i - 1, j]
            a[i][i - n + 1] = -1 / hx ** 2
        else:
            big_f[i][0] += mu(xi - hx, yi) / hx ** 2
        if i + n - 1 < a.shape[0]: #u[i + 1, j]
            a[i][i + n - 1] = -1 / hx ** 2
        else:
            big_f[i][0] += mu(xi + hx, yi) / hx ** 2

    return a, big_f

def reshape_u(u, n, exact_u, lx, ly):
    reshaped_u = []
    row = []
    #hx = lx / n
    #hy = ly / n
    for i in range(u.shape[0]):
        #xi = (i / (n - 1) + 1) * hx
        #yi = (i % (n - 1) + 1) * hy
        #row.append([u[i][0], exact_u(xi, yi)])
        row.append(u[i][0])
        if len(row) == n - 1:
            reshaped_u.append(row)
            row = []
    return reshaped_u

def elliptic(f, mu, lx, ly, n, eps):
    a, big_f = get_a_and_f(f, mu, lx, ly, n)
    u, _ = seidel(a, big_f, eps)
    #return reshape_u(u, n, mu, lx, ly), a, big_f
    return reshape_u(u, n, mu, lx, ly)