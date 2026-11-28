#!/usr/bin/env bash
# rlab starts research/experiments/<card>/run.sh; the toy experiment itself lives in
# research/experiments/toy/ (run.sh + frozen config.yaml), shared with the toy-run cards.
set -euo pipefail

card_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$card_dir/../toy/run.sh"
