#!/bin/bash
# Example Slurm job for running the MPI benchmark on ARCHER2 (or any Slurm cluster).
# ARCHER2 nodes have 128 cores; this runs 1..128 processes on one node.
# Usage: sbatch archer2/mpi_scaling.slurm
#SBATCH --job-name=trap-scaling
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=128
#SBATCH --time=00:20:00
#SBATCH --partition=standard
#SBATCH --qos=short
#SBATCH --account=<your-budget-code>

module load cray-python
source $HOME/venv/bin/activate          # with numba and mpi4py installed
export OMP_NUM_THREADS=1

for p in 1 2 4 8 16 32 64 96 128; do
  srun --ntasks=$p --cpu-bind=cores python src/mpi_integrate.py 409600000 5 >> results/archer2_strong_scaling.csv
done
