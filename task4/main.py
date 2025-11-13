from numpy import linalg
from task4.eigenvalues_partial import power_method, dot_product_method
from utils import empty_print
import numpy as np
import scipy

def print_answer(a):
    print("Исходная матрица:")
    print(a)
    print("Точное максимальное по модулю собственное число = ", max(map(abs, linalg.eigvals(a))))
    value_power, vector_power, _ = power_method(a, 1e-6)
    print("Собственное число по степенному методу = ", value_power)
    print("Собственный вектор:")
    print(vector_power)
    value_dot, vector_dot, _ = dot_product_method(a, 1e-6)
    print("Собственное число по методу скалярных произведений = ", value_dot)
    print("Собственный вектор:")
    print(vector_dot)

    print("Сравнение кол-ва итераций при разных eps:")
    _, _, counter_power1 = power_method(a, 1e-4)
    _, _, counter_dot1 = dot_product_method(a, 1e-4)
    print("1e-4: ст. м. = ", counter_power1, ", м. ск. пр. = ", counter_dot1)
    _, _, counter_power2 = power_method(a, 1e-6)
    _, _, counter_dot2 = dot_product_method(a, 1e-6)
    print("1e-6: ст. м. = ", counter_power2, ", м. ск. пр. = ", counter_dot2)
    _, _, counter_power3 = power_method(a, 1e-8)
    _, _, counter_dot3 = dot_product_method(a, 1e-8)
    print("1e-8: ст. м. = ", counter_power3, ", м. ск. пр. = ", counter_dot3)
    _, _, counter_power4 = power_method(a, 1e-10)
    _, _, counter_dot4 = dot_product_method(a, 1e-10)
    print("1e-10: ст. м. = ", counter_power4, ", м. ск. пр. = ", counter_dot4)

    empty_print()

def main():
    a1 = np.array([[1, 0, 0], [0, 3, 1], [0, 0, 3]])
    print_answer(a1)

    a2 = scipy.linalg.hilbert(4)
    print_answer(a2)

    a3 = np.array([[1.48213, 0.05316, 1.08254],
                   [0.05316, 1.13958, 0.01617],
                   [1.08254, 0.01617, 1.48271]])
    print_answer(a3)

if __name__ == "__main__":
    main()