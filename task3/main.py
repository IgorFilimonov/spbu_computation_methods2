import numpy as np
from numpy import linalg
from random import random
from task3.iterative_methods import simple_iteration, seidel
from utils import empty_print

def print_answer(a, b, eps):
    print("Исходная матрица:")
    print(a)
    print("Правая часть:")
    print(b)
    print("eps = ", eps)
    print("Решение:")
    print(linalg.solve(a, b))
    x_iter, count_iter = simple_iteration(a, b, eps)
    print("Решение методом простой итерации:")
    print(x_iter)
    x_seidel, count_seidel = seidel(a, b, eps)
    print("Решение методом Зейделя:")
    print(x_seidel)
    print("Кол-во итераций: в простой итерации = ", count_iter, ", в Зейделе = ", count_seidel)

    empty_print()

def generate_big_matrix_test():
    matrix = np.zeros((1001, 1001))
    for i in range(matrix.shape[0]):
        matrix[i][i] = 1001
    for i in range(matrix.shape[0]):
        for j in range (i + 1, matrix.shape[1]):
            if random() > 0.7:
                matrix[i][j] = 1
    for i in range(matrix.shape[0]):
        for j in range(i):
            matrix[i][j] = matrix[j][i]

    b = np.ones((matrix.shape[0], 1))

    return matrix, b

def main():
    a1 = np.array([[-5.2, 1.9, 0.0, 0.0, 0.0],
                   [2.3, -5.2, 1.9, 0.0, 0.0],
                   [0.0, 2.3, -5.2, 1.9, 0.0],
                   [0.0, 0.0, 2.3, -5.2, 1.9],
                   [0.0, 0.0, 0.0, 2.3, -5.2]])
    b1 = np.array([[1], [2], [3], [4], [5]])
    print_answer(a1, b1, 1e-5)

    a2 = np.array([[25, 15, -5], [15, 18, 0], [-5, 0, 11]])
    b2 = np.array([[1], [1], [1]])
    print_answer(a2, b2, 1e-6)

    a3 = np.array([[15, 6, 7], [2, -4, -2], [3, 2, 6]])
    b3 = np.array([[1.5], [1.5], [1.5]])
    print_answer(a3, b3, 1e-9)

    a4, b4 = generate_big_matrix_test()
    print_answer(a4, b4, 1e-16)

if __name__ == "__main__":
    main()