#!/usr/bin/env bash
# One conv-net run on the Bocconi HPC (Slurm partition `stud`, one MIG GPU slice).
# Submit from the code snapshot's root on the login node:
#     sbatch --job-name=<run name> research/experiments/convnet/slurm_job.sh <run name> <run.sh args>
# LPL_EXPERIMENT picks the experiment folder (default convnet; `swap` for Fig. 4): its run.sh
# runs and the run folder lands in research/experiments/$LPL_EXPERIMENT/runs/<run name>/.
# The snapshot is `git archive` of a pushed commit (its id is in GIT_REVISION); the locked
# environment is installed once with `uv sync --frozen --no-dev` and CIFAR-10 is extracted
# under data/cifar10 before submitting. The run folder lands in
# the experiment's runs/<run name>/, with the same files as the HF Jobs runs.
# The stud QoS allows 12 CPUs and 2 GPUs per user, so 6 CPUs (5 loader workers) let two
# jobs run side by side.
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --gres=gpu:4g.40gb:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
run_name="$1"
shift

experiment="${LPL_EXPERIMENT:-convnet}"
run_dir="$PWD/research/experiments/$experiment/runs/$run_name"
mkdir -p "$run_dir"
export RLAB_RUN_DIR="$run_dir"
export RLAB_METRICS="$run_dir/metrics.jsonl"
export LPL_NUM_WORKERS="${LPL_NUM_WORKERS:-5}"

{
    echo "slurm job $SLURM_JOB_ID on $(hostname), code $(cat GIT_REVISION)"
    nvidia-smi
    status=0
    bash "research/experiments/$experiment/run.sh" "$@" || status=$?
    echo "$status" >"$run_dir/exit_code"
    exit "$status"
} 2>&1 | tee "$run_dir/log.txt"
exit "${PIPESTATUS[0]}"
