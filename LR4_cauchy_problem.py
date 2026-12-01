# Лабораторна робота 4. Задача Коші. Варіант 9
# y' = -A/y^2 - 0.4*x/(0.8 + x), y(1) = 0.5, [1; 3], h = 0.2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

A = 1.0
def f(x, y):
    return -A / y**2 - 0.4 * x / (0.8 + x)

def euler(x0, y0, h, n):
    xs = [x0 + i * h for i in range(n + 1)]
    ys = [y0]
    for i in range(n):
        ys.append(ys[-1] + h * f(xs[i], ys[-1]))
    return xs, ys

def rk4(x0, y0, h, n):
    xs = [x0 + i * h for i in range(n + 1)]
    ys = [y0]
    for i in range(n):
        x, y = xs[i], ys[-1]
        k1 = f(x, y)
        k2 = f(x + h / 2, y + h / 2 * k1)
        k3 = f(x + h / 2, y + h / 2 * k2)
        k4 = f(x + h, y + h * k3)
        ys.append(y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
    return xs, ys

x0, y0, h, b = 1.0, 0.5, 0.2, 3.0
n = round((b - x0) / h)
xs, ye = euler(x0, y0, h, n)
_, yr = rk4(x0, y0, h, n)

print(" i x_i Euler Runge-Kutta")
for i in range(n + 1):
    print(f"{i:3d} {xs[i]:4.1f} {ye[i]:12.6f} {yr[i]:12.6f}")

# перший крок докладно
k1 = f(1.0, 0.5); k2 = f(1.1, 0.5 + 0.1 * k1); k3 = f(1.1, 0.5 + 0.1 * k2); k4 = f(1.2, 0.5 + 0.2 * k3)
print("first step: f0 =", k1, "Euler y1 =", 0.5 + 0.2 * k1)
print("k1..k4 =", k1, k2, k3, k4, "y1 =", 0.5 + 0.2 / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
print("y for k2:", 0.5 + 0.1 * k1, " y for k3:", 0.5 + 0.1 * k2, " y for k4:", 0.5 + 0.2 * k3)

# опорний розв'язок: зупинка при y -> 0
def hit(x, y): return y[0] - 1e-3
hit.terminal = True; hit.direction = -1
sol = solve_ivp(lambda x, y: [f(x, y[0])], [1, 3], [0.5], method="DOP853", rtol=1e-12, atol=1e-14, events=hit, dense_output=True)
print("reference stop at x =", sol.t[-1], " y =", sol.y[0][-1])
# y -> 0 more precisely
def hit2(x, y): return y[0] - 1e-6
hit2.terminal = True; hit2.direction = -1
sol2 = solve_ivp(lambda x, y: [f(x, y[0])], [1, 3], [0.5], method="DOP853", rtol=1e-12, atol=1e-14, events=hit2)
print("x where y=1e-6:", sol2.t[-1])

# --- похибка на відрізку [1; 1.03], де розв'язок існує ---
bb = 1.03
ref = solve_ivp(lambda x, y: [f(x, y[0])], [1, bb], [0.5], method="DOP853", rtol=1e-13, atol=1e-15, dense_output=True)
print("\nПохибка на [1; 1.03]")
res = {}
for hh in (0.01, 0.005, 0.0025):
    m = round((bb - 1) / hh)
    xe, ye_ = euler(1.0, 0.5, hh, m)
    _, yr_ = rk4(1.0, 0.5, hh, m)
    exact = ref.sol(bb)[0]
    res[hh] = (ye_[-1], yr_[-1], exact)
    print(f"h={hh}: Euler={ye_[-1]:.8f} err={abs(ye_[-1]-exact):.3e}  RK4={yr_[-1]:.10f} err={abs(yr_[-1]-exact):.3e}  exact={exact:.10f}")
# оцінка Рунге
for (h1, h2) in ((0.01, 0.005), (0.005, 0.0025)):
    eE = abs(res[h2][0] - res[h1][0]) / (2**1 - 1)
    eR = abs(res[h2][1] - res[h1][1]) / (2**4 - 1)
    print(f"Runge est h={h2}: Euler {eE:.3e}  RK4 {eR:.3e}")

# графіки
plt.figure(figsize=(8, 5))
plt.plot(xs, ye, "o-", label="Ейлер")
plt.plot(xs, yr, "s--", label="Рунге–Кутта 4-го порядку")
plt.axhline(0, color="gray", lw=0.8)
plt.xlabel("x"); plt.ylabel("y"); plt.grid(); plt.legend()
plt.title("Чисельні розв'язки на [1; 3], h = 0,2")
plt.savefig("lr4_plot1.png", dpi=150); plt.close()

xx = np.linspace(1, sol2.t[-1], 400)
sol3 = solve_ivp(lambda x, y: [f(x, y[0])], [1, 1.04], [0.5], method="DOP853", rtol=1e-12, atol=1e-14, dense_output=True)
tt = np.linspace(1, sol2.t[-1], 400)
plt.figure(figsize=(8, 5))
plt.plot(sol2.t, sol2.y[0], "k-", lw=2, label="Опорний розв'язок (дрібний крок)")
plt.plot(xs[:4], ye[:4], "o-", label="Ейлер, h = 0,2")
plt.plot(xs[:4], yr[:4], "s--", label="Рунге–Кутта, h = 0,2")
plt.axvline(sol2.t[-1], color="g", ls=":", label=f"x ≈ {sol2.t[-1]:.4f}, y → 0")
plt.axhline(0, color="gray", lw=0.8)
plt.ylim(-12, 1)
plt.xlabel("x"); plt.ylabel("y"); plt.grid(); plt.legend()
plt.title("Околиця точки x₀ = 1")
plt.savefig("lr4_plot2.png", dpi=150); plt.close()
