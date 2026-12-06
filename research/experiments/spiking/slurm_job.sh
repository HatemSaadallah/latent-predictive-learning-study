#!/usr/bin/env bash
# Several spiking runs side by side in one CPU job on the Bocconi HPC (partition `stud`).
# Submit from the code snapshot's root on the login node:
#     sbatch --job-name=<name> research/experiments/spiking/slurm_job.sh <condition>:<seed> ...
# Each simulation is one single-threaded process, so one job runs as many as it has CPUs; the
# stud QoS allows 12 CPUs and 2 running jobs per user. Every run gets its own folder,
# research/experiments/spiking/runs/<condition>-s<seed>/, and is started by run.sh.
# SPIKING_HOME holds the built simulator (build_simulator.sh): Boost, Auryn and the authors'
# spiking_simulations folder.
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%x-%j.out
set -uo pipefail

spiking_home="${SPIKING_HOME:-$HOME/spiking}"
# The cluster's OpenMPI 5 module lacks libraries at run time (libhcoll); Intel MPI runs.
module load "${SPIKING_MPI_MODULE:-mpi/intelmpi/mpi}"
export LD_LIBRARY_PATH="$spiking_home/boost/lib:${LD_LIBRARY_PATH:-}"
export SPIKING_SIMULATOR_DIR="$spiking_home/lpl/spiking_simulations"
# As in the authors' run scripts: keeps hwloc from probing for a display.
export HWLOC_COMPONENTS=-gl
export PATH="$HOME/.local/bin:$PATH"

echo "slurm job $SLURM_JOB_ID on $(hostname), code $(cat GIT_REVISION), runs: $*"
runs_dir="$PWD/research/experiments/spiking/runs"
for run in "$@"; do
    condition="${run%%:*}"
    seed="${run##*:}"
    run_dir="$runs_dir/$condition-s$seed"
    mkdir -p "$run_dir"
    (
        export RLAB_RUN_DIR="$run_dir"
        export RLAB_METRICS="$run_dir/metrics.jsonl"
        status=0
        bash research/experiments/spiking/run.sh "$condition" "$seed" >"$run_dir/log.txt" 2>&1 || status=$?
        echo "$status" >"$run_dir/exit_code"
    ) &
done
wait
failed=0
for run in "$@"; do
    run_dir="$runs_dir/${run%%:*}-s${run##*:}"
    code="$(cat "$run_dir/exit_code")"
    echo "$run exit code $code"
    if [[ "$code" != "0" ]]; then
        failed=1
    fi
done
exit "$failed"
