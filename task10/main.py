from task10.unconditional_opt import gradient, heavy_ball, nesterov, newton
from utils import empty_print
import numpy as np

def answer(f, x0, gamma, alpha, beta, eps):
    min_grad, counter_grad, time_grad = gradient(f, x0, gamma, eps)
    print("Минимум методом градиентного спуска:")
    print(min_grad)
    print("Кол-во итераций:")
    print(counter_grad)
    print("Затраченное время:")
    print(time_grad)

    min_hb, counter_hb, time_hb = heavy_ball(f, x0, alpha, beta, eps)
    print("Минимум методом тяжелого шарика:")
    print(min_hb)
    print("Кол-во итераций:")
    print(counter_hb)
    print("Затраченное время:")
    print(time_hb)

    min_nest, counter_nest, time_nest = nesterov(f, x0, alpha, beta, eps)
    print("Минимум методом Нестерова:")
    print(min_nest)
    print("Кол-во итераций:")
    print(counter_nest)
    print("Затраченное время:")
    print(time_nest)


    min_newt, counter_newt, time_newt = newton(f, x0, eps)
    print("Минимум методом Ньютона:")
    print(min_newt)
    print("Кол-во итераций:")
    print(counter_newt)
    print("Затраченное время:")
    print(time_newt)

    empty_print()

def main():
    f1 = lambda x: x[0] ** 2 + x[1] ** 2
    answer(f1, np.array([1, -1]), 0.3, 0.3, 0.1, 1e-9)

    f2 = lambda x: ((x[0] - 2) + (x[1] - 1)) ** 2 / 4 + ((x[0] - 2) - (x[1] - 1)) ** 2
    answer(f2, np.array([-1, 0.1]), 0.4, 0.4, 0.03, 1e-9)

    f3 = lambda x: np.sin(1 / 2 * x[0]) * np.cos(1 / 3 * x[1])
    answer(f3, np.array([-3.5, 1]), 0.3, 0.3, 0.4, 1e-9)

if __name__ == "__main__":
    main()