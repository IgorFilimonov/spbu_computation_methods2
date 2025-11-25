from task8.heat_equation import implicit, explicit
import numpy as np
from matplotlib import pyplot as plt, cm

def main():
    """
    Вид уравнения:
    u_t(x, t) = k * u_xx(x, t) + f(x, t)
    k > 0, 0 < x < a, 0 < t < T
    u(x, 0) = mu(x), 0 <= x <= a
    u(0, t) = mu1(t), 0 <= t <= T
    u(a, t) = mu2(t), 0 <= t <= T
    """

    u1_i = implicit(
        k = 1 / (np.pi ** 2),
        f = lambda x, t: 0,
        a = 1,
        t = 1,
        mu = lambda x: 1 / (np.pi ** 2) * np.sin(np.pi * x),
        mu1 = lambda x: 0,
        mu2 = lambda x: 0,
        n = 30,
        m = 30
    )
    fig1, ax1 = plt.subplots(subplot_kw = {"projection": "3d"})
    x1, t1 = np.meshgrid(u1_i[0], u1_i[1])
    ax1.plot_surface(x1, t1, u1_i[2], cmap = cm.viridis, alpha = 0.7)
    ax1.view_init(elev = 30, azim = 45, roll = 0)
    plt.show()

    u1_e = explicit(
        k = 1 / (np.pi ** 2),
        f = lambda x, t: 0,
        a = 1,
        t = 1,
        mu = lambda x: 1 / (np.pi ** 2) * np.sin(np.pi * x),
        mu1 = lambda x: 0,
        mu2 = lambda x: 0,
        n = 20,
        m = 30
    )
    fig2, ax2 = plt.subplots(subplot_kw = {"projection": "3d"})
    x2, t2 = np.meshgrid(u1_e[0], u1_e[1])
    ax2.plot_surface(x2, t2, u1_e[2], cmap = cm.plasma, alpha = 0.7)
    ax2.view_init(elev = 30, azim = 45, roll = 0)
    plt.show()

    u2_i = implicit(
        k = 1,
        f = lambda x, t: 0,
        a = 1,
        t = 0.1,
        mu = lambda x: 2 * np.sin(2 * np.pi * x) - np.sin(3 * np.pi * x),
        mu1 = lambda x: 0,
        mu2 = lambda x: 0,
        n = 30,
        m = 30
    )
    fig3, ax3 = plt.subplots(subplot_kw = {"projection": "3d"})
    x3, t3 = np.meshgrid(u2_i[0], u2_i[1])
    ax3.plot_surface(x3, t3, u2_i[2], cmap = cm.viridis, alpha = 0.7)
    ax3.view_init(elev = 30, azim = 0, roll = 0)
    plt.show()

    u2_e = explicit(
        k = 1,
        f = lambda x, t: 0,
        a = 1,
        t = 0.1,
        mu = lambda x: 2 * np.sin(2 * np.pi * x) - np.sin(3 * np.pi * x),
        mu1 = lambda x: 0,
        mu2 = lambda x: 0,
        n = 17,
        m = 30
    )
    fig4, ax4 = plt.subplots(subplot_kw = {"projection": "3d"})
    x4, t4 = np.meshgrid(u2_e[0], u2_e[1])
    ax4.plot_surface(x4, t4, u2_e[2], cmap = cm.viridis, alpha = 0.7)
    ax4.view_init(elev = 30, azim = 45, roll = 0)
    plt.show()

    u3_i = implicit(
        k = 1,
        f = lambda x, t: 2 * np.cos(2 * t + 1) + 4 * np.cos(2 * x),
        a = 10,
        t = 10,
        mu = lambda x: np.sin(1) + np.cos(2 * x),
        mu1 = lambda t: 1 + np.sin(2 * t + 1),
        mu2 = lambda t: np.cos(6) + np.sin(2 * t + 1),
        n = 20,
        m = 100
    )
    fig5, ax5 = plt.subplots(subplot_kw = {"projection": "3d"})
    x5, t5 = np.meshgrid(u3_i[0], u3_i[1])
    ax5.plot_surface(x5, t5, u3_i[2], cmap = cm.viridis, alpha = 0.7)
    ax5.view_init(elev = 30, azim = 45, roll = 0)

    u3_e = explicit(
        k = 1,
        f = lambda x, t: 2 * np.cos(2 * t + 1) + 4 * np.cos(2 * x),
        a = 10,
        t = 10,
        mu = lambda x: np.sin(1) + np.cos(2 * x),
        mu1 = lambda t: 1 + np.sin(2 * t + 1),
        mu2 = lambda t: np.cos(6) + np.sin(2 * t + 1),
        n = 20,
        m = 100
    )
    fig6, ax6 = plt.subplots(subplot_kw = {"projection": "3d"})
    x6, t6 = np.meshgrid(u3_e[0], u3_e[1])
    ax6.plot_surface(x6, t6, u3_e[2], cmap = cm.plasma, alpha = 0.7)
    ax6.view_init(elev = 30, azim = 45, roll = 0)
    plt.show()

if __name__ == "__main__":
    main()