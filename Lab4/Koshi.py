import sys
import json
import numpy as np
import matplotlib.pyplot as plt

def read_input(path):
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return float(data["h"])

def f(x, Y):
    z1, z2 = Y
    dz1 = z2
    dz2 = ((x + 1) / x) * z2 + 2 * ((x - 1) / x) * z1
    return np.array([dz1, dz2])

def exact_solution(x):
    return (5/9) * np.exp(2 * (x - 1)) + ((3 * x + 1) / 9) * np.exp(1 - x)

def euler(f, x0, y0, x_end, h):
    n = int(round((x_end - x0) / h))
    x_vals = np.linspace(x0, x_end, n + 1)
    Y_vals = np.zeros((n + 1, len(y0)))
    Y_vals[0] = y0

    for i in range(n):
        Y_vals[i+1] = Y_vals[i] + h * f(x_vals[i], Y_vals[i])
    return x_vals, Y_vals

def rk4(f, x0, y0, x_end, h):
    n = int(round((x_end - x0) / h))
    x_vals = np.linspace(x0, x_end, n + 1)
    Y_vals = np.zeros((n + 1, len(y0)))
    Y_vals[0] = y0

    for i in range(n):
        x = x_vals[i]
        Y = Y_vals[i]
        K1 = h * f(x, Y)
        K2 = h * f(x + h/2, Y + K1/2)
        K3 = h * f(x + h/2, Y + K2/2)
        K4 = h * f(x + h, Y + K3)
        Y_vals[i+1] = Y + (K1 + 2*K2 + 2*K3 + K4) / 6
    return x_vals, Y_vals

def adams(f, x0, y0, x_end, h):
    n = int(round((x_end - x0) / h))
    x_vals = np.linspace(x0, x_end, n + 1)
    
    _, Y_rk = rk4(f, x0, y0, x0 + 3*h, h)
    Y_vals = np.zeros((n + 1, len(y0)))
    Y_vals[:4] = Y_rk[:4]
    
    F = np.zeros((4, len(y0)))
    for i in range(4):
        F[i] = f(x_vals[i], Y_vals[i])
        
    for i in range(3, n):
        Y_pred = Y_vals[i] + (h / 24) * (55*F[3] - 59*F[2] + 37*F[1] - 9*F[0])
        F_pred = f(x_vals[i+1], Y_pred)
        Y_vals[i+1] = Y_vals[i] + (h / 24) * (9*F_pred + 19*F[3] - 5*F[2] + F[1])
        F[0] = F[1]
        F[1] = F[2]
        F[2] = F[3]
        F[3] = f(x_vals[i+1], Y_vals[i+1])
        
    return x_vals, Y_vals

def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "1.json"
    h = read_input(path)

    x0, x_end = 1.0, 2.0
    y0, y0_prime = 1.0, 1.0
    Y0 = np.array([y0, y0_prime])

    print(f"Отрезок: [{x0}, {x_end}], шаг h = {h}")
    print(f"Начальные условия: y({x0}) = {y0}, y'({x0}) = {y0_prime}\n")

    x_e, Y_e = euler(f, x0, Y0, x_end, h)
    x_r, Y_r = rk4(f, x0, Y0, x_end, h)
    x_a, Y_a = adams(f, x0, Y0, x_end, h)

    print(f"{'x':>5} | {'Точное y':>10} | {'Эйлер':>10} | {'RK4':>10} | {'Адамс':>10} | {'Погр. Эйлера':>10} | {'Погр. RK4':>10} | {'Погр. Адамса':>10}")
    print("-" * 100)
    for i in range(len(x_e)):
        x = x_e[i]
        y_ex = exact_solution(x)
        print(f"{x:5.2f} | {y_ex:10.6f} | {Y_e[i,0]:10.6f} | {Y_r[i,0]:10.6f} | {Y_a[i,0]:10.6f} | {abs(Y_e[i,0]-y_ex):12.2e} | {abs(Y_r[i,0]-y_ex):10.2e} | {abs(Y_a[i,0]-y_ex):12.2e}")

    _, Y_e_2h = euler(f, x0, Y0, x_end, 2*h)
    _, Y_r_2h = rk4(f, x0, Y0, x_end, 2*h)
    _, Y_a_2h = adams(f, x0, Y0, x_end, 2*h)

    y_e_h, y_e_2h = Y_e[-1, 0], Y_e_2h[-1, 0]
    y_r_h, y_r_2h = Y_r[-1, 0], Y_r_2h[-1, 0]
    y_a_h, y_a_2h = Y_a[-1, 0], Y_a_2h[-1, 0]
    
    y_exact_end = exact_solution(x_end)

    print("\nОценка погрешности методом Рунге-Ромберга")
    print(f"{'Метод':<5} | {'p':>2} | {'y(h)':>10} | {'y(2h)':>10} | {'Оценка R':>10} | {'Уточненное':>10} | {'Факт. погр.':>10}")
    print("-" * 76)

    def print_rr(name, y_h, y_2h, p):
        R = abs(y_h - y_2h) / (2**p - 1)
        y_ref = y_h + (y_h - y_2h) / (2**p - 1)
        actual_err = abs(y_ref - y_exact_end)
        print(f"{name:<5} | {p:2d} | {y_h:10.6f} | {y_2h:10.6f} | {R:10.2e} | {y_ref:10.6f} | {actual_err:11.2e}")

    print_rr("Эйлер", y_e_h, y_e_2h, p=1)
    print_rr("RK4", y_r_h, y_r_2h, p=4)
    print_rr("Адамс", y_a_h, y_a_2h, p=4)

    print(f"\nТочное значение в x={x_end}: {y_exact_end:.8f}")

    x_plot = np.linspace(x0, x_end, 200)
    y_plot = [exact_solution(x) for x in x_plot]

    plt.figure(figsize=(10, 6))
    plt.plot(x_plot, y_plot, 'k-', linewidth=2, label='Точное решение')
    plt.plot(x_e, Y_e[:, 0], 'ro--', label='Метод Эйлера')
    plt.plot(x_r, Y_r[:, 0], 'bs-.', label='Рунге-Кутта 4')
    plt.plot(x_a, Y_a[:, 0], 'g^-', label='Адамс 4')
    
    plt.title(f'Решение задачи Коши, h={h}')
    plt.xlabel('x')
    plt.ylabel('y(x)')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.show()

if __name__ == "__main__":
    main()