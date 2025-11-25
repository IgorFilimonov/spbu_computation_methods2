import numpy as np

def explicit(k, f, a, t, mu, mu1, mu2, n, m):
    xs = np.linspace(0, a, n + 1)
    ts = np.linspace(0, t, m + 1)

    h = a / n
    tau = t / m

    approx = np.zeros((m + 1, n + 1))

    for i in range(n + 1):
        approx[0, i] = mu(xs[i])

    for j in range(1, m + 1):
        approx[j, 0] = mu1(ts[j])
        approx[j, n] = mu2(ts[j])

    for j in range(1, m + 1):
        for i in range(1, n):
            r = tau * k / h ** 2
            approx[j, i] = (
                    r * approx[j - 1, i - 1]
                    + (1 - 2 * r) * approx[j - 1, i]
                    + r * approx[j - 1, i + 1]
                    + tau * f(xs[i], ts[j - 1])
            )

    return xs, ts, approx

def implicit(k, f, a, t, mu, mu1, mu2, n, m):
    xs = np.linspace(0, a, n + 1)
    ts = np.linspace(0, t, m + 1)

    h = a / n
    tau = t / m

    a = np.zeros((n + 1, n + 1))
    a[0, 0] = 1
    for i in range(1, n):
        a[i, i - 1] = -tau * k / h ** 2
        a[i, i] = 2 * tau * k / h ** 2 + 1
        a[i, i + 1] = -tau * k / h ** 2
    a[n, n] = 1

    approx = np.zeros((m + 1, n + 1))

    for i in range(n + 1):
        approx[0, i] = mu(xs[i])

    for j in range(1, m + 1):
        approx[j, 0] = mu1(ts[j])
        approx[j, n] = mu2(ts[j])

    for j in range(1, m + 1):
        b = np.zeros(n + 1)
        b[0] = mu1(ts[j])
        for i in range(1, n):
            b[i] = approx[j - 1, i] + tau * f(xs[i], ts[j])
        b[n] = mu2(ts[j])

        new_approx = np.linalg.solve(a, b)
        approx[j] = new_approx

    return xs, ts, approx