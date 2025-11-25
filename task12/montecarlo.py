import numpy as np

def classic_method(f, n, a, b, y_min = 0, y_max = 1):
    points = np.array([
        (np.random.uniform(a, b), np.random.uniform(y_min, y_max)) for _ in range(n)
    ])
    internal_points_count = 0
    for i in range(0, n):
        if points[i, 1] <= f(points[i, 0]):
            internal_points_count += 1

    rectangle_area = (b - a) * (y_max - y_min)
    points_ratio = internal_points_count / n

    return points_ratio * rectangle_area

def density_method(f, density, n, a, b):
    points = []
    while len(points) < n:
        random = np.random.uniform(0, 1, 2)
        point_x = a + random[0] * (b - a)
        point_y = random[1] * 4 / np.pi
        if 0 <= point_y <= density(point_x):
            points.append(point_x)

    s_points = [f(x) / density(x) for x in points]
    s = np.sum(np.array(s_points))

    return 1 / n * s