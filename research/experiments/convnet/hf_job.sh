#!/usr/bin/env bash
# Runs inside a Hugging Face Job (see launch_hf.sh): fetch the frozen code snapshot from the
# private runs repo, install the locked environment, download CIFAR-10 (torchvision checks the
# MD5s), run the shared experiment's run.sh, and upload the run folder back to the repo, even
# when the run fails, so every run is recorded.
# Arguments are passed to run.sh unchanged: [condition [seed ...]].
# Environment: LPL_REPO (dataset repo id), LPL_RUN_NAME (folder under runs/), HF_TOKEN (secret),
# and optionally RLAB_TIMING=1 or RLAB_SMOKE=1, LPL_NUM_WORKERS.
set -euo pipefail
: "${LPL_REPO:?}" "${LPL_RUN_NAME:?}" "${HF_TOKEN:?}"

hf_cli() {
    uvx --quiet --from huggingface_hub hf "$@"
}

workdir=/tmp/lpl
mkdir -p "$workdir"
hf_cli download "$LPL_REPO" --repo-type dataset --include 'code/*' --local-dir "$workdir"
project_root="$workdir/code"
cd "$project_root"

run_dir="$project_root/research/experiments/convnet/runs/$LPL_RUN_NAME"
mkdir -p "$run_dir"
export RLAB_RUN_DIR="$run_dir"
export RLAB_METRICS="$run_dir/metrics.jsonl"

upload_run() {
    hf_cli upload "$LPL_REPO" "$run_dir" "runs/$LPL_RUN_NAME" --repo-type dataset \
        --commit-message "run $LPL_RUN_NAME" || echo "upload of $LPL_RUN_NAME failed" >&2
}
trap upload_run EXIT

{
    nvidia-smi
    # The Toronto server times out under many parallel jobs, so the archive comes from the
    # runs repo; torchvision still checks its MD5 and extracts it.
    hf_cli download "$LPL_REPO" data/cifar-10-python.tar.gz --repo-type dataset --local-dir "$workdir"
    mkdir -p data/cifar10
    mv "$workdir/data/cifar-10-python.tar.gz" data/cifar10/
    uv sync --frozen --no-dev
    uv run --frozen python -m neuroscience_project.lpl.data --data-root data/cifar10
    status=0
    bash research/experiments/convnet/run.sh "$@" || status=$?
    echo "$status" >"$run_dir/exit_code"
    exit "$status"
} 2>&1 | tee "$run_dir/log.txt"
exit "${PIPESTATUS[0]}"
