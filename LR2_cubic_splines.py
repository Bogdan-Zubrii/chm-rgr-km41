# Лабораторна робота 2. Кубічні сплайни. Варіант 9
# f(x) = sqrt(2x^3 - 4x + 3), граничні умови 2-го роду: S''(a) = A, S''(b) = B
import numpy as np
import matplotlib.pyplot as plt

def f(x):
    return np.sqrt(2 * x**3 - 4 * x + 3)

# відрізок, кількість проміжків і крок (11 точок)
a, b = 0, 2
n = 10
h = (b - a) / n

# значення других похідних на кінцях (довільні)
A = -0.7698
B = 0.8771

# вузли та значення функції у вузлах
x = np.array([a + i * h for i in range(n + 1)])
y = f(x)

# M[i] - друга похідна сплайна у вузлі x[i]; M[0] = A, M[n] = B
# Для i = 1..n-1: h*M[i-1] + 4h*M[i] + h*M[i+1] = 6*(y[i+1] - 2*y[i] + y[i-1]) / h
m = n - 1
C = np.zeros((m, m))
d = np.zeros(m)
for i in range(m):
    C[i][i] = 4 * h
    if i > 0:
        C[i][i - 1] = h
    if i < m - 1:
        C[i][i + 1] = h
    d[i] = 6 * (y[i + 2] - 2 * y[i + 1] + y[i]) / h
d[0] -= h * A
d[m - 1] -= h * B

M = np.zeros(n + 1)
M[0] = A
M[n] = B
M[1:n] = np.linalg.solve(C, d)

def spline(t):
    # знаходимо відрізок [x[i], x[i+1]], якому належить t
    i = int((t - a) / h)
    if i == n:
        i = n - 1
    return (M[i] * (x[i + 1] - t)**3 / (6 * h)
            + M[i + 1] * (t - x[i])**3 / (6 * h)
            + (y[i] - M[i] * h**2 / 6) * (x[i + 1] - t) / h
            + (y[i + 1] - M[i + 1] * h**2 / 6) * (t - x[i]) / h)

# таблиця вузлів
for i in range(n + 1):
    print(i, round(x[i], 1), round(y[i], 6), round(M[i], 6))

# графік
t = np.linspace(a, b, 500)
S = np.array([spline(ti) for ti in t])
print("max |f - S| =", max(abs(f(t) - S)))

plt.plot(t, f(t), "b-", label="y = f(x)")
plt.plot(t, S, "r--", label="y = S(x)")
plt.plot(x, y, "ko", label="вузли")
plt.xlabel("x")
plt.ylabel("y")
plt.grid()
plt.legend()
plt.title("Кубічний сплайн, варіант 9")
plt.savefig("lr2_plot.png", dpi=150)
plt.show()
