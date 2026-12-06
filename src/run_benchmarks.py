"""Run every experiment and write results/*.csv. Takes a few minutes.

  1. implementations.csv  python loop vs NumPy vs Numba (1 core), N = 4,096,000
  2. strong_scaling.csv   MPI on 1..P processes, fixed total N (small and large problem)
  3. weak_scaling.csv     MPI on 1..P processes, fixed N per process
  4. threads.csv          Numba prange on 1..P threads
"""
import csv
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
RES.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
import integrate  # noqa: E402

N_ASSIGN = 4_096_000            # same problem size as the ARCHER2 coursework
N_LARGE = 409_600_000           # 100x larger, so computation outweighs communication
N_WEAK = 102_400_000            # per-process size for weak scaling
REPEATS = 5
MAX_P = os.cpu_count()


def best_of(fn, n, repeats=REPEATS):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        val = fn(n)
        times.append(time.perf_counter() - t0)
    return statistics.median(times), val


def implementations():
    integrate.numba_serial(1000); integrate.numba_parallel(1000)   # compile first
    rows = []
    for name, fn, reps in [("Python loop", integrate.python_loop, 3), ("NumPy vectorised", integrate.numpy_vec, REPEATS),
                           ("Numba JIT (1 core)", integrate.numba_serial, REPEATS)]:
        t, v = best_of(fn, N_ASSIGN, reps)
        rows.append({"implementation": name, "n": N_ASSIGN, "median_seconds": f"{t:.6f}", "result": f"{v:.15f}", "abs_error": f"{abs(v - math.pi):.3e}"})
        print(rows[-1], flush=True)
    write("implementations.csv", rows)


def mpi_run(p, n):
    out = subprocess.run(["mpiexec", "-n", str(p), sys.executable, str(ROOT / "src" / "mpi_integrate.py"), str(n), str(REPEATS)],
                         capture_output=True, text=True, check=True, cwd=ROOT / "src").stdout
    rows = [line.split(",") for line in out.strip().splitlines()]
    return statistics.median(float(r[3]) for r in rows), float(rows[0][4]), float(rows[0][5])


def strong_scaling():
    rows = []
    for n in [N_ASSIGN, N_LARGE]:
        for p in range(1, MAX_P + 1):
            t, v, err = mpi_run(p, n)
            rows.append({"n": n, "processes": p, "median_seconds": f"{t:.6f}", "result": f"{v:.15f}", "abs_error": f"{err:.3e}"})
            print(rows[-1], flush=True)
    write("strong_scaling.csv", rows)


def weak_scaling():
    rows = []
    for p in range(1, MAX_P + 1):
        t, v, err = mpi_run(p, N_WEAK * p)
        rows.append({"n_per_process": N_WEAK, "processes": p, "n_total": N_WEAK * p, "median_seconds": f"{t:.6f}", "abs_error": f"{err:.3e}"})
        print(rows[-1], flush=True)
    write("weak_scaling.csv", rows)


def threads():
    from numba import set_num_threads
    integrate.numba_parallel(1000)
    rows = []
    for k in range(1, MAX_P + 1):
        set_num_threads(k)
        t, v = best_of(integrate.numba_parallel, N_LARGE)
        rows.append({"threads": k, "n": N_LARGE, "median_seconds": f"{t:.6f}", "abs_error": f"{abs(v - math.pi):.3e}"})
        print(rows[-1], flush=True)
    write("threads.csv", rows)


def write(name, rows):
    with open(RES / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    import numba, numpy, mpi4py
    from mpi4py import MPI
    info = (f"machine: {platform.processor() or platform.machine()} | cores available: {MAX_P} | python {platform.python_version()} | "
            f"numpy {numpy.__version__} | numba {numba.__version__} | mpi4py {mpi4py.__version__} | {MPI.Get_library_version().splitlines()[0].strip()}")
    (RES / "environment.txt").write_text(info + "\n")
    print(info)
    steps = sys.argv[1:] or ["implementations", "strong", "weak", "threads"]
    if "implementations" in steps: implementations()
    if "strong" in steps: strong_scaling()
    if "weak" in steps: weak_scaling()
    if "threads" in steps: threads()
