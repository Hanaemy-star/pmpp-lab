import torch
import time

from statistics import median


device = "cuda"

header = f"{'N':<12} {'CPU (ms)':>12} {'GPU (ms)':>12} {'Speedup':>10}"

def cpu_benchmark(n: int) -> float:
    t1 = torch.randn(10 ** n, dtype=torch.float32)
    t2 = torch.randn(10 ** n, dtype=torch.float32)

    time_list = []
    for _ in range(30):
        start = time.perf_counter()
    
        t3 = t1 + t2
    
        end = time.perf_counter()

        time_list.append((end - start) * 1000) 

    return median(time_list)

def gpu_benchmark(n: int) -> float:
    t1 = torch.randn(10 ** n, dtype=torch.float32, device=device)
    t2 = torch.randn(10 ** n, dtype=torch.float32, device=device)

    torch.cuda.synchronize()

    time_list = []
    for _ in range(30):
        start = time.perf_counter()

        t3 = t1 + t2

        torch.cuda.synchronize()

        end = time.perf_counter()

        time_list.append((end - start) * 1000) 
    return median(time_list)

# warmup
for n in range(7):
    t1 = torch.randn(10 ** n)
    t2 = torch.randn(10 ** n)

    t3 = t1 + t2

    t3 = t1.to(device) + t2.to(device)

# benchmark
print(header)
print("-" * len(header))

for pow in range(2, 8):
    cpu_ms = cpu_benchmark(pow)
    gpu_ms = gpu_benchmark(pow)
    speedup = cpu_ms / gpu_ms

    print(f"{10 ** pow:<12} {cpu_ms:>12.4f} {gpu_ms:>12.4f} {speedup:>9.4f}x")
