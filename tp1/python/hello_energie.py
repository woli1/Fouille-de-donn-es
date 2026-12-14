import resource
import subprocess
import sys
import time

N_RUNS = 100
POWER_WATTS = 10.0  # Puissance moyenne supposée (P ≈ 10 W)

t_wall_start = time.perf_counter()
total_cpu_time_ms = 0.0

for _ in range(N_RUNS):
    usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_before = usage_before.ru_utime + usage_before.ru_stime

    subprocess.run(
        [sys.executable, "-c", 'print("Hello, World!")'],
        stdout=subprocess.DEVNULL,
        check=True,
    )

    usage_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_after = usage_after.ru_utime + usage_after.ru_stime
    total_cpu_time_ms += (cpu_after - cpu_before) * 1000

t_wall_elapsed = time.perf_counter() - t_wall_start

avg_cpu_time_ms = total_cpu_time_ms / N_RUNS
energy_per_run_j = POWER_WATTS * (avg_cpu_time_ms / 1000)
total_energy_j = POWER_WATTS * (total_cpu_time_ms / 1000)
consumption_per_run_wh = energy_per_run_j / 3600
total_consumption_wh = total_energy_j / 3600

print(f"Nombre d'exécutions : {N_RUNS}")
print(f"Temps CPU total      : {total_cpu_time_ms:.2f} ms")
print(f"Temps CPU moyen      : {avg_cpu_time_ms:.2f} ms / exécution")
print(f"Temps écoulé (wall)  : {t_wall_elapsed * 1000:.2f} ms total")
print(f"Énergie estimée (E=Pt): {energy_per_run_j:.4f} J / exécution ({total_energy_j:.2f} J au total)")
print(
    f"Consommation électrique : {consumption_per_run_wh:.8f} Wh / exécution "
    f"({total_consumption_wh:.8f} Wh au total)"
)