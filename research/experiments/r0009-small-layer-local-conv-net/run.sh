#!/usr/bin/env bash
# rlab starts research/experiments/<card>/run.sh; the conv-net experiment itself lives in
# research/experiments/convnet/ (run.sh + frozen config.yaml), shared with the conv-net cards.
# This card only smoke-tests it, with the config's default condition (full LPL).
set -euo pipefail

card_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$card_dir/../convnet/run.sh"
