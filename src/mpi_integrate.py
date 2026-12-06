"""MPI trapezoidal integration: each process sums its own block, MPI.Reduce combines them.

Usage:  mpiexec -n P python src/mpi_integrate.py N REPEATS
Prints one CSV line per repeat from rank 0: processes,n,repeat,seconds,result,abs_error
"""
import math
import sys
import time

from mpi4py import MPI

from integrate import partial_sum

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
n = int(sys.argv[1])
repeats = int(sys.argv[2]) if len(sys.argv) > 2 else 5

partial_sum(rank, size, 1000)          # warm-up: triggers / loads the Numba compile
for r in range(repeats):
    comm.Barrier()                      # start everyone together, like MPI_Barrier in the coursework
    t0 = MPI.Wtime()
    local = partial_sum(rank, size, n)
    total = comm.reduce(local, op=MPI.SUM, root=0)
    elapsed = comm.reduce(MPI.Wtime() - t0, op=MPI.MAX, root=0)   # slowest process = wall time
    if rank == 0:
        print(f"{size},{n},{r},{elapsed:.6f},{total:.15f},{abs(total - math.pi):.3e}", flush=True)
