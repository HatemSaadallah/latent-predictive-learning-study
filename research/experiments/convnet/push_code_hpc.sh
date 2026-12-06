#!/usr/bin/env bash
# Put a code snapshot on the Bocconi HPC: `git archive` of a commit, so the files are exactly
# the committed ones (LF line endings, no uncommitted edits), plus its id in GIT_REVISION.
# Usage, from the project root on your machine (VPN on):
#     HPC_LOGIN=<student-id>@<hpc-login> research/experiments/convnet/push_code_hpc.sh <commit> \
#         [run folder to link from another snapshot ...]
# The snapshot lands in ~/lpl-repro/code-<short id>. CIFAR-10 is linked from $HPC_DATA (default
# ~/lpl-repro/data/cifar10); each extra argument (e.g.
# ~/lpl-repro/code-diag1/research/experiments/swap/runs/swap-pretrain-s01) is linked into the
# same experiment's runs/ folder, so a later stage finds an earlier stage's checkpoints.
set -euo pipefail

: "${HPC_LOGIN:?set HPC_LOGIN=<student-id>@<hpc-login>}"
commit="$(git rev-parse --short "$1")"
shift
data="${HPC_DATA:-\$HOME/lpl-repro/data/cifar10}"
snapshot="\$HOME/lpl-repro/code-$commit"

links=""
for run_folder in "$@"; do
    relative="research/experiments/${run_folder#*/research/experiments/}"
    links+="ln -sfn $run_folder $relative; "
done

git archive --format=tar "$commit" | ssh "$HPC_LOGIN" "set -euo pipefail
mkdir -p $snapshot && cd $snapshot && tar -xf -
echo $commit > GIT_REVISION
mkdir -p data && ln -sfn $data data/cifar10
for experiment in research/experiments/*/; do mkdir -p \$experiment/runs; done
$links
\$HOME/.local/bin/uv sync --frozen --no-dev
echo snapshot ready: $snapshot"
