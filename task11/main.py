from task11.contidional_opt import penalty, barrier, modified_lagrange
import numpy as np

from utils import empty_print

def main():
    f1 = lambda x: (x[0]) ** 2 + (x[1]) ** 2
    phis1 = [lambda x: x[0] + x[1] + 1]
    x, counter, time = penalty(f1, phis1, [], np.array([20, 1]), 10.0, 1.5, 1e-6)
    print("Минимум методом штрафных функций:")
    print(x)
    print("Кол-во итераций:")
    print(counter)
    print("Затраченное время:")
    print(time)

    x, counter, time = barrier(f1, phis1, np.array([-3.4, -0.31]), 100, 0.7, 1e-6)
    print("Минимум методом барьерных функций:")
    print(x)
    print("Кол-во итераций:")
    print(counter)
    print("Затраченное время:")
    print(time)

    x, counter, time = modified_lagrange(f1, phis1, np.array([30, 6]), 0.1, np.array([0.1]), 0.1, 1e-6)
    print("Минимум методом модифицированных функций Лагранжа:")
    print(x)
    print("Кол-во итераций:")
    print(counter)
    print("Затраченное время:")
    print(time)

    empty_print()

    f2 = lambda x: x[0] * x[1]
    phis2 = [lambda x: x[0] ** 2 + x[1] ** 2 - 25]
    x, counter, time = penalty(f2, phis2, [], np.array([-3, -9]), 1.0, 1.5, 1e-6)
    print("Минимум методом штрафных функций:")
    print(x)
    print("Кол-во итераций:")
    print(counter)
    print("Затраченное время:")
    print(time)

    x, counter, time = barrier(f2, phis2, np.array([3, 3]), 1.0, 0.7, 1e-6)
    print("Минимум методом барьерных функций:")
    print(x)
    print("Кол-во итераций:")
    print(counter)
    print("Затраченное время:")
    print(time)

    x, counter, time = modified_lagrange(f2, phis2, np.array([30, 6]), 0.1, np.array([0.1]), 0.1, 1e-6)
    print("Минимум методом модифицированных функций Лагранжа:")
    print(x)
    print("Кол-во итераций:")
    print(counter)
    print("Затраченное время:")
    print(time)

    empty_print()

    f2 = lambda x: ((x[0] - 2) + (x[1] - 1)) ** 2 / 4 + ((x[0] - 2) - (x[1] - 1)) ** 2
    phis2 = [lambda x: x[0] + x[1] - 3]
    x, counter, time = penalty(f2, phis2, [], np.array([-15, 30]), 10.0, 1.5, 1e-6)
    print("Минимум методом штрафных функций:")
    print(x)
    print("Кол-во итераций:")
    print(counter)
    print("Затраченное время:")
    print(time)

    x, counter, time = barrier(f2, phis2, np.array([-1, 3]), 1.0, 0.7, 1e-6)
    print("Минимум методом барьеров:")
    print(x)
    print("Кол-во итераций:")
    print(counter)
    print("Затраченное время:")
    print(time)

    x, counter, time = modified_lagrange(f2, phis2, np.array([30, 6]), 0.1, np.array([0.1]), 0.1, 1e-6)
    print("Минимум методом модифицированных функций Лагранжа:")
    print(x)
    print("Кол-во итераций:")
    print(counter)
    print("Затраченное время:")
    print(time)

if __name__ == "__main__":
    main()