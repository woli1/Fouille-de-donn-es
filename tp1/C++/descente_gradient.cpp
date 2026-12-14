#include <cmath>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

constexpr double POWER_WATTS = 10.0; // P ≈ 10 W
constexpr int MAX_ITER = 2000;
constexpr int CHECK_EVERY = 50;
constexpr double TOL = 1e-6;

struct Dataset {
    std::vector<double> x;
    std::vector<double> y;
};

static Dataset make_dataset() {
    const int n = 50;
    std::vector<double> raw_x(n), raw_y(n);
    double sum_x = 0.0;

    for (int i = 0; i < n; ++i) {
        double x = (i + 1) * 0.1;
        raw_x[i] = x;
        raw_y[i] = 2.0 + 3.0 * x + 0.2 * std::sin(static_cast<double>(i));
        sum_x += x;
    }

    double mean_x = sum_x / n;
    double sq_diff_x = 0.0;
    for (double x : raw_x) {
        double d = x - mean_x;
        sq_diff_x += d * d;
    }
    double std_x = std::sqrt(sq_diff_x / n);

    Dataset ds;
    ds.x.resize(n);
    ds.y = raw_y;
    for (int i = 0; i < n; ++i) {
        ds.x[i] = (raw_x[i] - mean_x) / std_x;
    }
    return ds;
}

static double compute_cost(const std::vector<double>& x, const std::vector<double>& y,
                           double theta0, double theta1) {
    size_t m = x.size();
    double total_sq_err = 0.0;
    for (size_t i = 0; i < m; ++i) {
        double err = (theta0 + theta1 * x[i]) - y[i];
        if (std::abs(err) > 1e150) {
            return std::numeric_limits<double>::infinity();
        }
        total_sq_err += err * err;
    }
    return 0.5 * total_sq_err / static_cast<double>(m);
}

static void gradients(const std::vector<double>& x, const std::vector<double>& y,
                      double theta0, double theta1, double& grad0, double& grad1) {
    size_t m = x.size();
    double g0 = 0.0;
    double g1 = 0.0;
    for (size_t i = 0; i < m; ++i) {
        double err = (theta0 + theta1 * x[i]) - y[i];
        g0 += err;
        g1 += err * x[i];
    }
    grad0 = g0 / static_cast<double>(m);
    grad1 = g1 / static_cast<double>(m);
}

static double cpu_seconds_since(std::clock_t start) {
    return static_cast<double>(std::clock() - start) / static_cast<double>(CLOCKS_PER_SEC);
}

static void run_gradient_descent(const Dataset& ds, double alpha) {
    double theta0 = 0.0;
    double theta1 = 0.0;

    std::cout << "\n=== Descente de gradient (C++) avec alpha = " << alpha << " ===\n";
    std::clock_t cpu_start = std::clock();
    double prev_cost = compute_cost(ds.x, ds.y, theta0, theta1);
    std::string stop_reason = "Nombre maximal d'itérations atteint";

    for (int step = 1; step <= MAX_ITER; ++step) {
        double g0 = 0.0, g1 = 0.0;
        gradients(ds.x, ds.y, theta0, theta1, g0, g1);
        theta0 -= alpha * g0;
        theta1 -= alpha * g1;

        if (step % CHECK_EVERY == 0) {
            double curr_cost = compute_cost(ds.x, ds.y, theta0, theta1);
            double cpu_elapsed = cpu_seconds_since(cpu_start);
            double energy_j = POWER_WATTS * cpu_elapsed;

            std::cout << "Iter " << std::setw(4) << step
                      << " | J(theta) = " << std::setw(12) << std::fixed << std::setprecision(6) << curr_cost
                      << " | Temps CPU = " << std::setw(7) << std::setprecision(3) << (cpu_elapsed * 1000.0) << " ms"
                      << " | Energie = " << std::setw(8) << std::setprecision(5) << energy_j << " J\n";

            if (std::isnan(curr_cost) || std::isinf(curr_cost) || curr_cost > prev_cost) {
                stop_reason = "Arrêt : J(theta) a augmenté/divergé";
                break;
            }

            if (std::abs(prev_cost - curr_cost) < TOL) {
                stop_reason = "Arrêt : J(theta) ne bouge plus";
                break;
            }

            prev_cost = curr_cost;
        }
    }

    double total_cpu = cpu_seconds_since(cpu_start);
    double total_energy = POWER_WATTS * total_cpu;
    std::cout << "--> " << stop_reason << "\n";
    std::cout << "--> Bilan : theta0 = " << std::setprecision(4) << theta0
              << ", theta1 = " << theta1
              << ", CPU = " << std::setprecision(3) << (total_cpu * 1000.0) << " ms"
              << ", Energie = " << std::setprecision(5) << total_energy << " J\n";
}

int main() {
    Dataset ds = make_dataset();
    run_gradient_descent(ds, 0.1);
    run_gradient_descent(ds, 1.2);
    return 0;
}