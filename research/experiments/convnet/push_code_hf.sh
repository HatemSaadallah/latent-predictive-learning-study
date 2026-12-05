#!/usr/bin/env bash
# Upload the code a cloud run needs (package, lock, experiment folder, plan) to code/ in the
# private runs dataset $LPL_REPO, from the working tree. The git revision goes to
# code/GIT_REVISION and any uncommitted change to code/GIT_DIFF.patch, so the snapshot can be
# traced to the repository; each run also hashes its inputs (inputs.sha256.json).
# Usage: push_code_hf.sh   (needs HF_TOKEN and LPL_REPO)
set -euo pipefail
: "${LPL_REPO:?}" "${HF_TOKEN:?}"
project_root="$(git rev-parse --show-toplevel)"
cd "$project_root"

staging="$(mktemp -d)"
trap 'rm -rf "$staging"' EXIT
tar --exclude=__pycache__ -c src pyproject.toml uv.lock .python-version \
    research/experiments/convnet/config.yaml research/experiments/convnet/run.sh \
    research/experiments/convnet/hf_job.sh research/experiments/reproduction-plan.md |
    tar -x -C "$staging"
git rev-parse HEAD >"$staging/GIT_REVISION"
git diff HEAD -- src pyproject.toml uv.lock research/experiments >"$staging/GIT_DIFF.patch"

hf repos create "$LPL_REPO" --repo-type dataset --private --exist-ok
hf upload "$LPL_REPO" "$staging" code --repo-type dataset --delete '*' \
    --commit-message "code snapshot on $(cat "$staging/GIT_REVISION")"
