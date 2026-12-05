#!/usr/bin/env bash
# Start one conv-net run as a Hugging Face Job. The code it runs is the snapshot under code/ in
# the private dataset repo $LPL_REPO, uploaded by push_code_hf.sh; the run folder comes back to
# runs/<run name>/ in the same repo (download with
# `hf download "$LPL_REPO" --repo-type dataset --include "runs/<run name>/*"`).
# Usage: launch_hf.sh <run name> <flavor> <condition> [seed ...]
# Needs HF_TOKEN in the environment (passed to the job as a secret, never on the command line).
set -euo pipefail
: "${LPL_REPO:?set LPL_REPO to the private runs dataset}" "${HF_TOKEN:?}"
run_name="$1"
flavor="$2"
shift 2

job_env=(--env "LPL_REPO=$LPL_REPO" --env "LPL_RUN_NAME=$run_name")
for name in RLAB_TIMING RLAB_SMOKE LPL_NUM_WORKERS; do
    if [[ -n "${!name:-}" ]]; then
        job_env+=(--env "$name=${!name}")
    fi
done

script_url="https://huggingface.co/datasets/$LPL_REPO/resolve/main/code/research/experiments/convnet/hf_job.sh"
hf jobs run --detach --flavor "$flavor" --timeout "${LPL_TIMEOUT:-4h}" --name "lpl-$run_name" \
    --secrets HF_TOKEN "${job_env[@]}" \
    ghcr.io/astral-sh/uv:python3.12-bookworm \
    bash -c "curl -fsSL -H \"Authorization: Bearer \$HF_TOKEN\" $script_url -o /tmp/hf_job.sh && bash /tmp/hf_job.sh $*"
