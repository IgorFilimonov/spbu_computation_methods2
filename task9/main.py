from matplotlib import pyplot as plt, cm

from task9.elliptic import elliptic
import numpy as np

def exact_answer(n, exact_u, lx, ly):
    answer = np.zeros((n - 1, n - 1))
    hx = lx / n
    hy = ly / n
    for i in range(n - 1):
        for j in range(n - 1):
            xi = (i + 1) * hx
            yi = (j + 1) * hy
            answer[i][j] = exact_u(xi, yi)
    return answer

def get_xs_ys(n, lx, ly):
    xs = np.zeros(n - 1)
    ys = np.zeros(n - 1)
    hx = lx / n
    hy = ly / n
    for i in range(n - 1):
        xs[i] = (i + 1) * hx
        ys[i] = (i + 1) * hy
    return xs, ys

def main():
    f1 = lambda x, y: -6 * x * y - 2 * x
    mu1 = lambda x, y: x ** 3 * y + x * y ** 2
    u1 = elliptic(f1, mu1, 1, 1, 70, 1e-3)
    exact_answer1 = exact_answer(70, mu1, 1, 1)
    print("Норма разницы:")
    print(np.linalg.norm(u1 - exact_answer1))

    xs1, ys1 = get_xs_ys(70, 1, 1)
    x1, y1 = np.meshgrid(ys1, xs1)
    fig1, ax1 = plt.subplots(subplot_kw = {"projection": "3d"})
    ax1.plot_surface(x1, y1, np.array(u1), cmap = cm.viridis, alpha = 0.7)
    ax1.view_init(elev = 30, azim = 75, roll = 0)
    plt.show()

    fig2, ax2 = plt.subplots(subplot_kw = {"projection": "3d"})
    ax2.plot_surface(x1, y1, exact_answer1, cmap = cm.plasma, alpha = 0.7)
    ax2.view_init(elev = 30, azim = 75, roll = 0)
    plt.show()

    f2 = lambda x, y: 2 * np.sin(x) * np.cos(y)
    mu2 = lambda x, y: np.sin(x) * np.cos(y)
    u2 = elliptic(f2, mu2, np.pi, 1, 50, 1e-3)
    exact_answer2 = exact_answer(50, mu2, np.pi, 1)
    print("Норма разницы:")
    print(np.linalg.norm(u2 - exact_answer2))

    xs2, ys2 = get_xs_ys(50, np.pi, 1)
    x2, y2 = np.meshgrid(ys2, xs2)
    fig3, ax3 = plt.subplots(subplot_kw = {"projection": "3d"})
    ax3.plot_surface(x2, y2, np.array(u2), cmap = cm.viridis, alpha = 0.7)
    ax3.view_init(elev = 30, azim = 45, roll = 0)
    plt.show()

    fig4, ax4 = plt.subplots(subplot_kw = {"projection": "3d"})
    ax4.plot_surface(x2, y2, exact_answer2, cmap = cm.plasma, alpha = 0.7)
    ax4.view_init(elev = 30, azim = 45, roll = 0)
    plt.show()

    f3 = lambda x, y: -12 * x * y ** 3 - 12 * x ** 3 * y
    mu3 = lambda x, y: 2 * x ** 3 * y ** 3
    u3 = elliptic(f3, mu3, 1, 1, 50, 1e-3)
    exact_answer3 = exact_answer(50, mu3, 1, 1)
    print("Норма разницы:")
    print(np.linalg.norm(u3 - exact_answer3))

    xs3, ys3 = get_xs_ys(50, 1, 1)
    x3, y3 = np.meshgrid(ys3, xs3)
    fig5, ax5 = plt.subplots(subplot_kw = {"projection": "3d"})
    ax5.plot_surface(x3, y3, np.array(u3), cmap = cm.viridis, alpha = 0.7)
    ax3.view_init(elev = 30, azim = 45, roll = 0)
    plt.show()

    fig6, ax6 = plt.subplots(subplot_kw = {"projection": "3d"})
    ax6.plot_surface(x3, y3, exact_answer3, cmap = cm.plasma, alpha = 0.7)
    ax6.view_init(elev = 30, azim = 45, roll = 0)
    plt.show()

if __name__ == "__main__":
    main()