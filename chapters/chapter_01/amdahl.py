import matplotlib.pyplot as plt
import numpy as np

def amdahl_speedup(
    parallel_fraction: float,
    local_speedup: float | np.ndarray
) -> float | np.ndarray:
    return 1 / ((1 - parallel_fraction) + (parallel_fraction / local_speedup))

def theoretical_limit(
    parallel_fraction: float
) -> float:
    if parallel_fraction == 1:
        return 10 ** 7
    return 1 / (1 - parallel_fraction)


p_list = [0.5, 0.9, 0.99, 0.999]

s = np.arange(1, 1001)

def function(p: float, 
             s: np.ndarray
) -> np.ndarray:
    return amdahl_speedup(p, s) 

plt.figure(figsize=(10, 6))

for p in p_list:
    y = function(p, s)
    limit = theoretical_limit(p)
    
    line, = plt.plot(s, y, label=f"p = {p} (max ≈ {limit:.1f}x)")

    plt.axhline(limit, color=line.get_color(), linestyle="--", alpha=0.5)

plt.xscale("log")
plt.yscale("log")
plt.xlabel("Локальное ускорение S (число ядер / ускорение параллельной части)")
plt.ylabel("Итоговое ускорение системы (Speedup)")
plt.title("Закон Амдала (Amdahl's Law)")
plt.legend()
plt.grid(True, which="both", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("experiments/amdahl.png", dpi=150)
plt.show()
