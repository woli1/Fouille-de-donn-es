import math
import time

POWER_WATTS = 10.0  # P ≈ 10 W
MAX_ITER = 2000
CHECK_EVERY = 50
TOL = 1e-6  # Seuil de stagnation sur J


def make_dataset():
    raw_x = [i * 0.1 for i in range(1, 51)]
    raw_y = [2.0 + 3.0 * x + 0.2 * math.sin(i) for i, x in enumerate(raw_x)]

    mean_x = sum(raw_x) / len(raw_x)
    std_x = math.sqrt(sum((x - mean_x) ** 2 for x in raw_x) / len(raw_x))
    x_norm = [(x - mean_x) / std_x for x in raw_x]
    return x_norm, raw_y


def compute_cost(x, y, theta0, theta1):
    m = len(x)
    total_sq_err = 0.0
    for xi, yi in zip(x, y):
        pred = theta0 + theta1 * xi
        err = pred - yi
        if abs(err) > 1e150:
            return float("inf")
        total_sq_err += err * err
    return 0.5 * total_sq_err / m


def gradients(x, y, theta0, theta1):
    m = len(x)
    grad0 = 0.0
    grad1 = 0.0
    for xi, yi in zip(x, y):
        err = (theta0 + theta1 * xi) - yi
        grad0 += err
        grad1 += err * xi
    return grad0 / m, grad1 / m


def run_gradient_descent(x, y, alpha, max_iter=MAX_ITER, check_every=CHECK_EVERY, tol=TOL):
    theta0 = 0.0
    theta1 = 0.0

    print(f"\n=== Descente de gradient (Python) avec α = {alpha} ===")
    cpu_start = time.process_time()
    prev_cost = compute_cost(x, y, theta0, theta1)
    stop_reason = "Nombre maximal d'itérations atteint"

    for step in range(1, max_iter + 1):
        g0, g1 = gradients(x, y, theta0, theta1)
        theta0 -= alpha * g0
        theta1 -= alpha * g1

        if step % check_every == 0:
            curr_cost = compute_cost(x, y, theta0, theta1)
            cpu_elapsed = time.process_time() - cpu_start
            energy_j = POWER_WATTS * cpu_elapsed

            print(
                f"Iter {step:4d} | J(θ) = {curr_cost:12.6f} | "
                f"Temps CPU = {cpu_elapsed * 1000:7.3f} ms | "
                f"Énergie = {energy_j:8.5f} J"
            )

            if math.isnan(curr_cost) or math.isinf(curr_cost) or curr_cost > prev_cost:
                stop_reason = f"Arrêt : J(θ) a augmenté/divergé ({prev_cost:.6f} -> {curr_cost:.6f})"
                break

            if abs(prev_cost - curr_cost) < tol:
                stop_reason = f"Arrêt : J(θ) ne bouge plus (|ΔJ| = {abs(prev_cost - curr_cost):.2e} < {tol})"
                break

            prev_cost = curr_cost

    total_cpu = time.process_time() - cpu_start
    total_energy = POWER_WATTS * total_cpu
    print(f"--> {stop_reason}")
    print(f"--> Bilan : θ0 = {theta0:.4f}, θ1 = {theta1:.4f}, CPU = {total_cpu * 1000:.3f} ms, Énergie = {total_energy:.5f} J")


if __name__ == "__main__":
    x_data, y_data = make_dataset()
    run_gradient_descent(x_data, y_data, alpha=0.1)
    run_gradient_descent(x_data, y_data, alpha=1.2)