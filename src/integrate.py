"""Trapezoidal-rule integration of f(x) = 4 / (1 + x^2) over [0, 1].

The exact answer is pi, so every run can report its own numerical error.
Four implementations of the same calculation:

  python_loop   plain Python for-loop (the baseline)
  numpy_vec     vectorised NumPy (processed in chunks to bound memory)
  numba_serial  Numba JIT-compiled loop on one core
  numba_parallel Numba JIT with prange across threads
The MPI version (mpi_integrate.py) splits the interval across processes and
uses numba_serial on each process, then combines results with MPI.Reduce,
the same pattern as the ARCHER2 coursework code.
"""
import numpy as np
from numba import njit, prange

A, B = 0.0, 1.0


def f(x):
    return 4.0 / (1.0 + x * x)


def python_loop(n, a=A, b=B):
    h = (b - a) / n
    total = 0.5 * (f(a) + f(b))
    for i in range(1, n):
        total += f(a + i * h)
    return total * h


def numpy_vec(n, a=A, b=B, chunk=4_000_000):
    h = (b - a) / n
    total = 0.5 * (f(a) + f(b))
    for start in range(1, n, chunk):
        i = np.arange(start, min(start + chunk, n), dtype=np.float64)
        total += f(a + i * h).sum()
    return total * h


@njit(cache=True, fastmath=False)
def _interior_sum(start, stop, a, h):
    s = 0.0
    for i in range(start, stop):
        x = a + i * h
        s += 4.0 / (1.0 + x * x)
    return s


def numba_serial(n, a=A, b=B):
    h = (b - a) / n
    return (0.5 * (f(a) + f(b)) + _interior_sum(1, n, a, h)) * h


@njit(parallel=True, cache=True)
def _interior_sum_parallel(n, a, h):
    s = 0.0
    for i in prange(1, n):
        x = a + i * h
        s += 4.0 / (1.0 + x * x)
    return s


def numba_parallel(n, a=A, b=B):
    h = (b - a) / n
    return (0.5 * (f(a) + f(b)) + _interior_sum_parallel(n, a, h)) * h


def partial_sum(rank, size, n, a=A, b=B):
    """Interior points 1..n-1 split into `size` contiguous blocks; block `rank` is summed."""
    h = (b - a) / n
    interior = n - 1
    base, extra = divmod(interior, size)
    start = 1 + rank * base + min(rank, extra)
    stop = start + base + (1 if rank < extra else 0)
    s = _interior_sum(start, stop, a, h)
    if rank == 0:
        s += 0.5 * (f(a) + f(b))
    return s * h
