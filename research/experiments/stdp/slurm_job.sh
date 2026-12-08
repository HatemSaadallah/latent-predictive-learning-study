#!/usr/bin/env bash
# The STDP protocols (plan §1.7) in one CPU job on the Bocconi HPC (partition `stud`).
# Submit from the code snapshot's root on the login node:
#     sbatch --job-name=stdp research/experiments/stdp/slurm_job.sh
# All 240 simulations (one neuron, 200 simulated seconds each) run in this job, four at a time,
# into research/experiments/stdp/runs/<job name>-<job id>/, started by run.sh.
# SPIKING_HOME holds Boost, Auryn and the authors' repository (spiking/build_simulator.sh).
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out
set -uo pipefail

export SPIKING_HOME="${SPIKING_HOME:-$HOME/spiking-intel}"
# The cluster's OpenMPI 5 module lacks libraries at run time (libhcoll); Intel MPI runs (D-K7).
module load "${SPIKING_MPI_MODULE:-mpi/intelmpi/mpi}"
export LD_LIBRARY_PATH="$SPIKING_HOME/boost/lib:${LD_LIBRARY_PATH:-}"
# As in the authors' run scripts: keeps hwloc from probing for a display.
export HWLOC_COMPONENTS=-gl
# One process per simulation needs no network; left to choose, Intel MPI tries InfiniBand.
export I_MPI_FABRICS=shm
export STDP_JOBS="${SLURM_CPUS_PER_TASK:-4}"
export PATH="$HOME/.local/bin:$PATH"
# Caps the log so a run that floods it cannot fill the shared disk quota.
log_limit_bytes=20000000

run_dir="$PWD/research/experiments/stdp/runs/$SLURM_JOB_NAME-$SLURM_JOB_ID"
mkdir -p "$run_dir"
export RLAB_RUN_DIR="$run_dir"
export RLAB_METRICS="$run_dir/metrics.jsonl"

echo "slurm job $SLURM_JOB_ID on $(hostname), code $(cat GIT_REVISION), run $run_dir"
bash research/experiments/stdp/run.sh 2>&1 | head -c "$log_limit_bytes" >"$run_dir/log.txt"
status="${PIPESTATUS[0]}"
echo "$status" >"$run_dir/exit_code"
echo "run.sh exit code $status"
exit "$status"
