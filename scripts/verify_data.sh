#!/usr/bin/env bash
# Rebuild the CIFAR-10 split, audit it for overlap and keep each command's full output and
# exit status as evidence for card r0006. Every check runs even if an earlier one fails; the
# script exits non-zero if any failed. Downloads CIFAR-10 to data/cifar10 if it is missing
# (the only network access).
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
evidence_dir="research/evidence/r0006-cifar-10-split-and-augmentation"
hash_dir="data/cifar10-audit"
summary="$evidence_dir/summary.txt"
mkdir -p "$evidence_dir"
echo "# data checks, $(date -Iseconds)" > "$summary"
failures=0

# Hashes of the files these checks cover, taken before they run, to match evidence to code.
lpl="src/neuroscience_project/lpl"
sha256sum uv.lock scripts/verify_data.sh "$lpl/__init__.py" "$lpl/data.py" "$lpl/split_audit.py" \
    "$lpl/near_duplicates.py" "$lpl/audit_figure.py" "$lpl/view_samples.py" \
    tests/test_lpl_data.py tests/test_near_duplicates.py > "$evidence_dir/sources.sha256"

record() {
    local name="$1"
    shift
    local log="$evidence_dir/$name.log"
    local status=0
    printf '$ %s\n' "$*" > "$log"
    "$@" >> "$log" 2>&1 || status=$?
    printf '# exit status: %d\n' "$status" >> "$log"
    printf '%-18s exit=%d  (%s)\n' "$name" "$status" "$*" >> "$summary"
    return "$status"
}

checks=(
    "ruff-format|uv run ruff format --check"
    "ruff-check|uv run ruff check"
    "pyright|uv run pyright"
    "download|uv run python -m neuroscience_project.lpl.data"
    "split-audit|uv run python -m neuroscience_project.lpl.split_audit --out $evidence_dir/split_audit.json --hash-dir $hash_dir"
    "pytest|uv run pytest -v -rA tests/test_lpl_data.py tests/test_near_duplicates.py"
    "archive-md5|md5sum data/cifar10/cifar-10-python.tar.gz"
    "rlab-split-check|rlab data split-check $hash_dir/pretrain.sha256.txt $hash_dir/val.sha256.txt $hash_dir/test.sha256.txt"
    "rlab-hash|rlab data hash $hash_dir/pretrain.sha256.txt $hash_dir/val.sha256.txt $hash_dir/test.sha256.txt"
    "audit-figure|uv run python -m neuroscience_project.lpl.audit_figure --report $evidence_dir/split_audit.json --out $evidence_dir/closest_pairs.png"
    "review-figure|uv run python -m neuroscience_project.lpl.audit_figure --report $evidence_dir/split_audit.json --review test val --min-correlation 0.9 --out $evidence_dir/test_val_candidates.png"
    "view-samples|uv run python -m neuroscience_project.lpl.view_samples --out $evidence_dir/view_samples.png"
)
for check in "${checks[@]}"; do
    name="${check%%|*}"
    read -r -a command <<< "${check#*|}"
    record "$name" "${command[@]}" || failures=$((failures + 1))
done

echo "failed checks: $failures" >> "$summary"
cat "$summary"
exit $((failures > 0))
