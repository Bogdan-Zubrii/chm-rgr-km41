import math
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt

# варіант 9
def f(x):
    return math.sqrt(5 * x**3 - 4 * x + 2)

EPS = 2e-3

# параметри
a, b = 1.0, 2.0
N_NODES = 5
x1 = 1.3      # всередині [a; b], не вузол
x2 = 0.5      # x2 < a

h = (b - a) / (N_NODES - 1)
xs = [a + i * h for i in range(N_NODES)]
ys = [f(x) for x in xs]

X = sp.Symbol("x")


# Лагранж
def lagrange(xs, ys):
    total = 0
    for i in range(len(xs)):
        term = ys[i]
        for j in range(len(xs)):
            if i != j:
                term *= (X - xs[j]) / (xs[i] - xs[j])
        total += term
    return sp.expand(total)


# скінченні різниці (крок сталий)
def finite_differences(ys):
    table = [list(ys)]
    for k in range(1, len(ys)):
        prev = table[-1]
        table.append([prev[i + 1] - prev[i] for i in range(len(prev) - 1)])
    return table


# Ньютон
def newton(xs, table, h):
    coefs = [table[k][0] / (math.factorial(k) * h**k) for k in range(len(xs))]
    total = 0
    prod = 1
    for k in range(len(xs)):
        total += coefs[k] * prod
        prod *= (X - xs[k])
    return sp.expand(total), coefs


L = lagrange(xs, ys)
table = finite_differences(ys)
Nw, coefs = newton(xs, table, h)

Lf = sp.lambdify(X, L, "numpy")
Nf = sp.lambdify(X, Nw, "numpy")

# вивід
print(f"Проміжок [{a}; {b}], вузлів: {N_NODES}, крок h = {h}")
print("Вузли:", xs)
print("y у вузлах:", [round(y, 6) for y in ys])

print("\nТаблиця скінченних різниць:")
for k, row in enumerate(table):
    print(f"  порядок {k}:", [round(v, 6) for v in row])

print("\nL(x) =", sp.N(L, 6))

print("\nN(x) у формі Ньютона:")
print("  ", round(coefs[0], 6), end="")
for k in range(1, len(xs)):
    mult = "".join(f"*(x - {xs[j]})" for j in range(k))
    print(f" {coefs[k]:+.6f}{mult}", end="")
print()
print("N(x) =", sp.N(Nw, 6))

# L і N мають збігатися
razn = max(abs(Lf(t) - Nf(t)) for t in np.linspace(a, b, 50))
print("\nmax|L - N| =", razn)

print(f"\n{'':>4}{'x':>8}{'f(x)':>12}{'L(x)':>12}{'N(x)':>12}{'|f-L|':>12}{'|f-N|':>12}")
for name, x in (("x1", x1), ("x2", x2)):
    fv, lv, nv = f(x), float(Lf(x)), float(Nf(x))
    print(f"{name:>4}{x:>8}{fv:>12.6f}{lv:>12.6f}{nv:>12.6f}{abs(fv-lv):>12.6f}{abs(fv-nv):>12.6f}")
print("eps =", EPS)

# графік
t = np.linspace(x2 - 0.3, b + 0.3, 400)
plt.figure(figsize=(9, 6))
plt.plot(t, [f(v) for v in t], label="f(x)", linewidth=2)
plt.plot(t, Lf(t), "--", label="L(x) (Лагранж)")
plt.plot(t, Nf(t), ":", label="N(x) (Ньютон)", linewidth=2)
plt.scatter(xs, ys, color="red", zorder=5, label="вузли")
plt.scatter([x1, x2], [f(x1), f(x2)], color="green", marker="x", s=80, zorder=5, label="x1, x2")
plt.grid(True)
plt.legend()
plt.title("Інтерполяція, варіант 9")
plt.xlabel("x")
plt.ylabel("y")
plt.show()