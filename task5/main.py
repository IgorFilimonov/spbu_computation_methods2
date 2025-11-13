from numpy import linalg
import numpy as np
from task5.eigenvalues_full import jacobi, get_max_nondiag_element, get_optimal_element, check_eigenvalues
import scipy

def print_answer(a):
    print("Изначальная матрица:")
    print(a)
    print("Точные собственные числа:")
    print(linalg.eigvals(a))
    eigvalues_max, _ = jacobi(a, get_max_nondiag_element, 1e-6)
    print("Собственные числа по стратегии выбора максимального недиагонального элемента:")
    print(eigvalues_max)
    print("Все с. ч. попали в круги Гершгорина? ", check_eigenvalues(eigvalues_max, a))
    eigvalues_opt, _ = jacobi(a, get_optimal_element, 1e-6)
    print("Собственные числа по оптимальной стратегии:")
    print(eigvalues_opt)
    print("Все с. ч. попали в круги Гершгорина? ", check_eigenvalues(eigvalues_opt, a))

    print("Сравнение кол-ва итераций при разных eps:")
    _, counter_max1 = jacobi(a, get_max_nondiag_element, 1e-4)
    _, counter_opt1 = jacobi(a, get_optimal_element, 1e-4)
    print("1e-4: м. н. эл. = ", counter_max1, ", опт. = ", counter_opt1)
    _, counter_max2 = jacobi(a, get_max_nondiag_element, 1e-6)
    _, counter_opt2 = jacobi(a, get_optimal_element, 1e-6)
    print("1e-6: м. н. эл. = ", counter_max2, ", опт. = ", counter_opt2)
    _, counter_max3 = jacobi(a, get_max_nondiag_element, 1e-8)
    _, counter_opt3 = jacobi(a, get_optimal_element, 1e-8)
    print("1e-8: м. н. эл. = ", counter_max3, ", опт. = ", counter_opt3)
    _, counter_max4 = jacobi(a, get_max_nondiag_element, 1e-10)
    _, counter_opt4 = jacobi(a, get_optimal_element, 1e-10)
    print("1e-10: м. н. эл. = ", counter_max4, ", опт. = ", counter_opt4)

def main():
    a1 = np.array([[1, 2, -1, 5], [2, 1, 3, 0], [-1, 3, 0, 4], [5, 0, 4, 2]])
    print_answer(a1)

    a2 = scipy.linalg.hilbert(50)
    print_answer(a2)

    a3 = np.array([[1.48213, 0.05316, 1.08254],
                   [0.05316, 1.13958, 0.01617],
                   [1.08254, 0.01617, 1.48271]])
    print_answer(a3)

if __name__ == "__main__":
    main()