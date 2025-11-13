import numpy as np
from task2.lu import lu
from task2.qr import qr
from numpy import linalg
from task1.condition import spectral, volume, angle
from utils import empty_print
import scipy

def print_answer(a, b):
    print("Исходная матрица:")
    print(a)
    print("Правая часть:")
    print(b)
    answer_lu, l, u = lu(a, b)
    print("Матрица L:")
    print(l)
    print("Матрица U:")
    print(u)
    answer_qr, q, r = qr(a, b)
    print("Матрица Q:")
    print(q)
    print("Матрица R:")
    print(r)

    answer = linalg.solve(a, b)
    print("Решение: ", answer)
    print("Решение методом LU: ", answer_lu)
    print("Решение методом QR: ", answer_qr)

    print("Числа обусловленности A: спектр. = ", spectral(a), ", объем. = ", volume(a), ", угл. = ", angle(a))
    print("Числа обусловленности L: спектр. = ", spectral(l), ", объем. = ", volume(l), ", угл. = ", angle(l))
    print("Числа обусловленности U: спектр. = ", spectral(u), ", объем. = ", volume(u), ", угл. = ", angle(u))
    print("Числа обусловленности Q: спектр. = ", spectral(q), ", объем. = ", volume(q), ", угл. = ", angle(q))
    print("Числа обусловленности R: спектр. = ", spectral(r), ", объем. = ", volume(r), ", угл. = ", angle(r))

    empty_print()

def main():
    a1 = np.array([[1, 0.99], [0.99, 0.98]])
    b1 = np.array([[1.99], [1.97]])
    print_answer(a1, b1)

    a2 = np.array([[-400.60, 199.80], [1198.80, -600.40]])
    b2 = np.array([[200], [-600]])
    print_answer(a2, b2)

    a3 = np.array([[-5.2, 1.9, 0.0, 0.0, 0.0],
                   [2.3, -5.2, 1.9, 0.0, 0.0],
                   [0.0, 2.3, -5.2, 1.9, 0.0],
                   [0.0, 0.0, 2.3, -5.2, 1.9],
                   [0.0, 0.0, 0.0, 2.3, -5.2]])
    b3 = np.array([[1], [2], [3], [4], [5]])
    print_answer(a3, b3)

    a4 = scipy.linalg.hilbert(5)
    b4 = np.array([[1], [2], [3], [4], [5]])
    print_answer(a4, b4)

if __name__ == "__main__":
    main()