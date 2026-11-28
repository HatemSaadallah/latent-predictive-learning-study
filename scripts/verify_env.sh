#!/usr/bin/env bash
# Re-run every environment check on this laptop and keep each command's full output and
# exit status as evidence, so a reviewer without the GPU can see what passed.
# Every check runs even if an earlier one fails; the script exits non-zero if any failed.
# Plain `nvidia-smi` is avoided because its process table names local file paths.
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
evidence_dir="research/evidence/r0005-python-environment-with-cuda-torch"
summary="$evidence_dir/summary.txt"
mkdir -p "$evidence_dir"
echo "# environment checks, $(date -Iseconds)" > "$summary"
failures=0

record() {
    local name="$1"
    shift
    local log="$evidence_dir/$name.log"
    local status=0
    printf '$ %s\n' "$*" > "$log"
    "$@" >> "$log" 2>&1 || status=$?
    printf '# exit status: %d\n' "$status" >> "$log"
    printf '%-14s exit=%d  (%s)\n' "$name" "$status" "$*" >> "$summary"
    return "$status"
}

checks=(
    "nvidia-gpu|nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv"
    "nvidia-driver|nvidia-smi -q -d COMPUTE"
    "uv-lock|uv lock --check"
    "uv-sync|uv sync --locked"
    "ruff-format|uv run ruff format --check"
    "ruff-check|uv run ruff check"
    "pyright|uv run pyright"
    "pytest|uv run pytest -v -rA"
    "cuda-check|uv run python -m neuroscience_project.cudacheck --out $evidence_dir/cuda_check.json"
    "envinfo|uv run python -m neuroscience_project.envinfo --run-dir $evidence_dir"
)
for check in "${checks[@]}"; do
    name="${check%%|*}"
    read -r -a command <<< "${check#*|}"
    record "$name" "${command[@]}" || failures=$((failures + 1))
done

# Hashes of the files these checks covered, so the evidence can be matched to the code.
sha256sum pyproject.toml uv.lock .python-version scripts/verify_env.sh \
    src/neuroscience_project/*.py tests/*.py > "$evidence_dir/sources.sha256"

echo "failed checks: $failures" >> "$summary"
cat "$summary"
exit $((failures > 0))
