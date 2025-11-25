import numdifftools as nd
from numpy import linalg
import numpy as np
import time

def gradient(f, x0, gamma, eps):
    start = time.time()
    counter = 0
    norm = eps + 1
    df = nd.Gradient(f)

    while norm >= eps:
        x0 = x0 - gamma * df(x0)
        norm = linalg.norm(df(x0), ord = np.inf)
        counter += 1

    return x0, counter, time.time() - start

def heavy_ball(f, x0, alpha, beta, eps):
    start = time.time()
    counter = 0
    df = nd.Gradient(f)
    norm = eps + 1
    prev_x = x0

    while norm >= eps:
        x = x0
        x0 = x0 - alpha * df(x0) + beta * (x0 - prev_x)
        prev_x = x
        norm = linalg.norm(df(x0), ord = np.inf)
        counter += 1

    return x0, counter, time.time() - start

def nesterov(f, x0, alpha, beta, eps):
    start = time.time()
    counter = 0
    norm = eps + 1
    df = nd.Gradient(f)
    y = x0

    while norm >= eps:
        x = x0
        x0 = y - alpha * df(y)
        y = x0 + beta * (x0 - x)
        norm = linalg.norm(df(y), ord = np.inf)
        counter += 1

    return y, counter, time.time() - start

def newton(f, x0, eps):
    start = time.time()
    counter = 0
    norm = eps + 1
    df = nd.Gradient(f)
    hs = nd.Hessian(f)

    while norm >= eps:
        h = hs(x0)
        x0 = linalg.solve(h, h @ x0 - df(x0))
        norm = linalg.norm(df(x0), ord = np.inf)
        counter += 1

    return x0, counter, time.time() - start