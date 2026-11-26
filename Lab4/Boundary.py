import sys
import json
import numpy as np
import matplotlib.pyplot as plt
from Koshi import rk4

def read_input(path):
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return float(data["h"])

def exact_solution(x):
    return np.exp(2 * x) + (3 * x + 1) * np.exp(-x)

def f_sys(x, Y):
    y, z = Y
    dy = z
    dz = ((x + 1) * z + 2 * (x - 1) * y) / x
    return np.array([dy, dz])

def shooting_method(h):
    eta0 = 2.5
    eta1 = 1.5
    
    def integrate(eta):
        y0 = eta
        z0 = 4.0
        d2y0 = z0 - 2 * eta
        
        y_h = y0 + h*z0 + (h**2 / 2) * d2y0
        z_h = z0 + h * d2y0
        
        _, Y_r = rk4(f_sys, h, np.array([y_h, z_h]), 1.0, h)
        y_end = Y_r[-1, 0]
        z_end = Y_r[-1, 1]
        return y_end, z_end

    def F(eta):
        y_end, z_end = integrate(eta)
        return z_end - 2 * y_end - (-9 * np.exp(-1))

    for _ in range(10):
        F0 = F(eta0)
        F1 = F(eta1)
        if abs(F1 - F0) < 1e-12:
            break
        eta_new = eta1 - F1 * (eta1 - eta0) / (F1 - F0)
        eta0, eta1 = eta1, eta_new

    y_h = eta1 + h*4.0 + (h**2 / 2) * (4.0 - 2*eta1)
    z_h = 4.0 + h * (4.0 - 2*eta1)
    x_r, Y_r = rk4(f_sys, h, np.array([y_h, z_h]), 1.0, h)
    
    x_full = np.concatenate(([0.0], x_r))
    y_full = np.concatenate(([eta1], Y_r[:, 0]))
    return x_full, y_full

def progon(a, b, c, d):
    n = len(b)
    P = [0.0] * n
    Q = [0.0] * n
    x = [0.0] * n

    P[0] = -c[0] / b[0]
    Q[0] = d[0] / b[0]
    for i in range(1, n):
        denom = b[i] + a[i] * P[i-1]
        P[i] = -c[i] / denom
        Q[i] = (d[i] - a[i] * Q[i-1]) / denom

    x[n-1] = Q[n-1]
    for i in range(n-2, -1, -1):
        x[i] = P[i] * x[i+1] + Q[i]

    return np.array(x)

def finite_difference(h):
    N = int(round(1.0 / h))
    x = np.linspace(0, 1, N + 1)
    
    a = np.zeros(N + 1)
    b = np.zeros(N + 1)
    c = np.zeros(N + 1)
    d = np.zeros(N + 1)
    
    b[0] = 1.0
    d[0] = 2.0
    
    for i in range(1, N):
        a[i] = x[i] / h**2 + (x[i] + 1) / (2 * h)
        b[i] = -2 * x[i] / h**2 - 2 * (x[i] - 1)
        c[i] = x[i] / h**2 - (x[i] + 1) / (2 * h)
        d[i] = 0.0

    a[N] = -1.0
    b[N] = 1.0 - 2 * h
    d[N] = -9 * h * np.exp(-1)
    
    y = progon(a, b, c, d)
    return x, y

def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "2.json"
    h = read_input(path)

    print(f"Шаг h = {h}\n")

    x_s, y_s = shooting_method(h)
    x_fd, y_fd = finite_difference(h)
    
    _, y_s_2h = shooting_method(2 * h)
    _, y_fd_2h = finite_difference(2 * h)

    print(f"{'x':>5} | {'Точное y':>10} | {'Стрельба':>10} | {'Разн.':>10} | {'Погр. Стр':>10} | {'Погр. Разн':>10}")
    print("-" * 70)
    
    step_print = int(round(0.1 / h)) if h <= 0.1 else 1
    for i in range(0, len(x_fd), step_print):
        x = x_fd[i]
        y_ex = exact_solution(x)
        
        idx_s = np.argmin(np.abs(x_s - x))
        y_s_val = y_s[idx_s]
        
        print(f"{x:5.2f} | {y_ex:10.6f} | {y_s_val:10.6f} | {y_fd[i]:10.6f} | {abs(y_s_val-y_ex):10.2e} | {abs(y_fd[i]-y_ex):10.2e}")

    print("\nОценка погрешности методом Рунге-Ромберга")
    y_exact_end = exact_solution(1.0)
    
    y_s_end = y_s[-1]
    y_s_end_2h = y_s_2h[-1]
    p_s = 4
    R_s = abs(y_s_end - y_s_end_2h) / (2**p_s - 1)
    y_s_refined = y_s_end + (y_s_end - y_s_end_2h) / (2**p_s - 1)
    
    y_fd_end = y_fd[-1]
    y_fd_end_2h = y_fd_2h[-1]
    p_fd = 2
    R_fd = abs(y_fd_end - y_fd_end_2h) / (2**p_fd - 1)
    y_fd_refined = y_fd_end + (y_fd_end - y_fd_end_2h) / (2**p_fd - 1)

    print(f"Точное значение y(1) = {y_exact_end:.8f}")
    print(f"Метод стрельбы: R = {R_s:.2e}, уточн. = {y_s_refined:.8f}, факт. погр. = {abs(y_s_refined-y_exact_end):.2e}")
    print(f"Разностный метод: R = {R_fd:.2e}, уточн. = {y_fd_refined:.8f}, факт. погр. = {abs(y_fd_refined-y_exact_end):.2e}")

    x_plot = np.linspace(0, 1, 200)
    y_plot = exact_solution(x_plot)

    plt.figure(figsize=(10, 6))
    plt.plot(x_plot, y_plot, 'k-', linewidth=2, label='Точное решение')
    plt.plot(x_s, y_s, 'ro--', label='Метод стрельбы')
    plt.plot(x_fd, y_fd, 'bs-.', label='Конечно-разностный')
    
    plt.title(f'Решение краевой задачи, h={h}')
    plt.xlabel('x')
    plt.ylabel('y(x)')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.show()

if __name__ == "__main__":
    main()