import torch
import time

from statistics import median


device = "cuda"

header = f"{'N':<12} {'CPU (ms)':>12} {'GPU (ms)':>12} {'Speedup':>10} {'СPU GB/s':>10} {'GPU GB/s':>10}"

def cpu_benchmark(n: int) -> tuple[float, float]:
    t1 = torch.randn(10 ** n, dtype=torch.float32)
    t2 = torch.randn(10 ** n, dtype=torch.float32)
    t3 = torch.empty_like(t1)

    time_list = []
    for _ in range(50):
        start = time.perf_counter()
    
        torch.add(t1, t2, out=t3)
    
        end = time.perf_counter()

        time_list.append((end - start) * 1000) 

    median_time_ms = median(time_list)
    median_time_sec = median_time_ms / 1000
    effective_bandwidth_gb = (12 * 10 ** n) / (median_time_sec * 10 ** 9)
    return (median_time_ms, effective_bandwidth_gb)

def gpu_benchmark(n: int) -> tuple[float, float]:
    t1 = torch.randn(10 ** n, dtype=torch.float32, device=device)
    t2 = torch.randn(10 ** n, dtype=torch.float32, device=device)
    t3 = torch.empty_like(t1) 

    torch.cuda.synchronize()
    
    time_list = []
    for _ in range(50):
        start = time.perf_counter()

        torch.add(t1, t2, out=t3)

        torch.cuda.synchronize()

        end = time.perf_counter()

        time_list.append((end - start) * 1000)
    
    median_time_ms = median(time_list)
    median_time_sec = median_time_ms / 1000
    effective_bandwidth_gb = (12 * 10 ** n) / (median_time_sec * 10 ** 9)
    return (median_time_ms, effective_bandwidth_gb)

# warmup
for n in range(2, 8):
    t1 = torch.randn(10 ** n)
    t2 = torch.randn(10 ** n)

    t3 = t1 + t2

    t3 = t1.to(device) + t2.to(device)

# benchmark
print(header)
print("-" * len(header))

for n in range(2, 8):
    cpu_ms, cpu_gb = cpu_benchmark(n)
    gpu_ms, gpu_gb = gpu_benchmark(n)
    speedup = cpu_ms / gpu_ms
    print(f"{10 ** n:<12} {cpu_ms:>12.4f} {gpu_ms:>12.4f} {speedup:>9.4f}x {cpu_gb:>10.2f} {gpu_gb:>10.2f}")
