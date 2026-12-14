#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <sys/resource.h>

static double get_child_cpu_seconds() {
    struct rusage usage {};
    if (getrusage(RUSAGE_CHILDREN, &usage) != 0) {
        return 0.0;
    }
    double user_sec = static_cast<double>(usage.ru_utime.tv_sec) +
                      static_cast<double>(usage.ru_utime.tv_usec) * 1e-6;
    double sys_sec = static_cast<double>(usage.ru_stime.tv_sec) +
                     static_cast<double>(usage.ru_stime.tv_usec) * 1e-6;
    return user_sec + sys_sec;
}

int main(int argc, char* argv[]) {
    if (argc > 1 && std::string(argv[1]) == "--once") {
        std::cout << "Hello, World!\n";
        return 0;
    }

    const int n_runs = 100;
    const double power_watts = 10.0; // P ≈ 10 W

    std::string cmd = std::string(argv[0]) + " --once > /dev/null";

    double total_cpu_ms = 0.0;
    for (int i = 0; i < n_runs; ++i) {
        double cpu_before = get_child_cpu_seconds();
        int rc = std::system(cmd.c_str());
        if (rc != 0) {
            std::cerr << "Erreur lors de l'exécution du sous-processus\n";
            return 1;
        }
        double cpu_after = get_child_cpu_seconds();
        total_cpu_ms += (cpu_after - cpu_before) * 1000.0;
    }

    double avg_cpu_ms = total_cpu_ms / n_runs;
    double energy_per_run = power_watts * (avg_cpu_ms / 1000.0);
    double total_energy = power_watts * (total_cpu_ms / 1000.0);
    double consumption_per_run_wh = energy_per_run / 3600.0;
    double total_consumption_wh = total_energy / 3600.0;

    std::cout << std::fixed;
    std::cout << "Nombre d'exécutions : " << n_runs << "\n";
    std::cout << "Temps CPU total      : " << std::setprecision(2) << total_cpu_ms << " ms\n";
    std::cout << "Temps CPU moyen      : " << std::setprecision(2) << avg_cpu_ms << " ms / exécution\n";
    std::cout << "Énergie estimée (E=Pt): " << std::setprecision(5) << energy_per_run
              << " J / exécution (" << std::setprecision(2) << total_energy << " J au total)\n";
    std::cout << "Consommation électrique : " << std::setprecision(8) << consumption_per_run_wh
              << " Wh / exécution (" << total_consumption_wh << " Wh au total)\n";
    return 0;
}