from task12.montecarlo import classic_method, density_method
import numpy as np

from utils import empty_print


def answer(f, const_density, linear_density, a, b, expected):
    print("Ожидаемое значение: ", expected)

    print("n = 50")
    answer_classic = classic_method(f, 50, a, b)
    answer_const = density_method(f, const_density, 50, a, b)
    answer_linear = density_method(f, linear_density, 50, a, b)
    print("Ответ классическим методом: ", answer_classic)
    print("Ответ с постоянной плотностью: ", answer_const)
    print("Ответ с линейной плотностью: ", answer_linear)

    print("n = 500")
    answer_classic = classic_method(f, 500, a, b)
    answer_const = density_method(f, const_density, 500, a, b)
    answer_linear = density_method(f, linear_density, 500, a, b)
    print("Ответ классическим методом: ", answer_classic)
    print("Ответ с постоянной плотностью: ", answer_const)
    print("Ответ с линейной плотностью: ", answer_linear)

    print("n = 5000")
    answer_classic = classic_method(f, 5000, a, b)
    answer_const = density_method(f, const_density, 5000, a, b)
    answer_linear = density_method(f, linear_density, 5000, a, b)
    print("Ответ классическим методом: ", answer_classic)
    print("Ответ с постоянной плотностью: ", answer_const)
    print("Ответ с линейной плотностью: ", answer_linear)

    empty_print()

def main():
    f = lambda x: np.cos(x)
    const_density = lambda x: 2 / np.pi
    linear_density = lambda x: 4 / np.pi - (8 * x) / (np.pi ** 2)
    answer(f, const_density, linear_density, 0, np.pi / 2, 1)

    f = lambda x: np.sin(x) / x
    const_density = lambda x: 2 / np.pi
    linear_density = lambda x: 4 / np.pi - (8 * x) / (np.pi ** 2)
    answer(f, const_density, linear_density, 0, np.pi / 2, 1.370762168154488)

if __name__ == "__main__":
    main()