# Лабораторна робота 3. Чисельне інтегрування. Варіант 9
# I = integral від -pi до -pi/6 від lg(3 + sin 3x) dx, eps = 1e-5

import numpy as np
from scipy.integrate import quad


def f(x):
    return np.log10(3 + np.sin(3 * x))


a, b = -np.pi, -np.pi / 6
eps = 1e-5


def trapezoid(n):
    h = (b - a) / n
    x = a + h * np.arange(n + 1)
    y = f(x)
    return h * (y[0] / 2 + y[1:-1].sum() + y[-1] / 2)


def simpson(n):          # n - парне
    h = (b - a) / n
    x = a + h * np.arange(n + 1)
    y = f(x)
    return h / 3 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum())


# 1) метод трапецій: n з оцінки похибки |R| <= (b-a)^3 * M2 / (12 n^2) <= eps
# f''(x) = -9(3 sin 3x + 1) / ((3 + sin 3x)^2 * ln 10), max|f''| при sin 3x = -1
M2 = 18 / (4 * np.log(10))
n_tr = int(np.ceil(np.sqrt((b - a) ** 3 * M2 / (12 * eps))))
I_tr = trapezoid(n_tr)
print("M2 =", M2)
print("Трапеції: n =", n_tr, " I =", I_tr)

# 2) метод Сімпсона з принципом Рунге: |S_2n - S_n| / 15 < eps
n = 2
while True:
    S_n, S_2n = simpson(n), simpson(2 * n)
    R = abs(S_2n - S_n) / 15
    print(n, 2 * n, S_n, S_2n, R)
    if R < eps:
        break
    n *= 2
print("Сімпсон: n =", 2 * n, " I =", S_2n)

# перевірка
exact = quad(f, a, b, epsabs=1e-13, epsrel=1e-13)[0]
print("quad  :", exact)
print("похибка трапецій:", abs(I_tr - exact))
print("похибка Сімпсона:", abs(S_2n - exact))
