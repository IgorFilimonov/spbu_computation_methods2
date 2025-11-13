from task1 import condition
from utils import empty_print
import numpy as np
from numpy import linalg

def print_answer(a, b, a_varied, b_varied):
    print("Исходная матрица:")
    print(a)

    spectral = condition.spectral(a)
    volume = condition.volume(a)
    angle = condition.angle(a)
    print("Числа обусловленности:")
    print("Спектральный = ", spectral, "\nОбъемный = ", volume, "\nУгловой = ", angle)

    print("Изначальная правая часть:")
    print(b)
    answer = linalg.solve(a, b)
    print("Изначальное решение:")
    print(answer)

    print("Проварьированная матрица:")
    print(a_varied)
    print("Проварьированная правая часть:")
    print(b_varied)
    answer_varied = linalg.solve(a_varied, b_varied)
    print("Проварьированное решение:")
    print(answer_varied)

    print("Норма разности решений:")
    print(linalg.norm(answer - answer_varied))

    empty_print()

def main():
    a1 = np.array([[1, 0.99], [0.99, 0.98]])
    b1 = np.array([[1.99], [1.97]])
    a1_varied = np.array([[1, 0.9], [0.9, 1]])
    b1_varied = np.array([[2], [2]])
    print_answer(a1, b1, a1_varied, b1_varied)

    a2 = np.array([[-400.60, 199.80], [1198.80, -600.40]])
    b2 = np.array([[200], [-600]])
    a2_varied = np.array([[-400.20, 199.70], [1199, -600.30]])
    b2_varied = np.array([[199], [-601]])
    print_answer(a2, b2, a2_varied, b2_varied)

    a3 = np.array([[-5.2, 1.9, 0.0, 0.0, 0.0],
                   [2.3, -5.2, 1.9, 0.0, 0.0],
                   [0.0, 2.3, -5.2, 1.9, 0.0],
                   [0.0, 0.0, 2.3, -5.2, 1.9],
                   [0.0, 0.0, 0.0, 2.3, -5.2]])
    b3 = np.array([[1], [2], [3], [4], [5]])
    a3_varied = np.array([[-5.3, 1.9, 0.0, 0.0, 0.0],
                          [2.3, -5.2, 1.8, 0.0, 0.0],
                          [0.0, 2.3, -5.2, 1.9, 0.0],
                          [0.0, 0.0, 2.3, -5.2, 1.9],
                          [0.0, 0.0, 0.0, 2.4, -5.2]])
    b3_varied = np.array([[1.1], [1.9], [3.2], [4.1], [4.97]])
    print_answer(a3, b3, a3_varied, b3_varied)

if __name__ == "__main__":
    main()