#!/usr/bin/env bash
# STDP induction protocols (Fig. 6, ED Fig. 7), plan §1.7 and criteria S1-S3 (§2.6). Usage:
#   run.sh
# SPIKING_HOME holds Boost, Auryn and the authors' repository as build_simulator.sh leaves
# them (research/experiments/spiking/build_simulator.sh, with Intel MPI's mpicxx on PATH);
# sim_lpl_stdp_protocol is built there with the same flags if it is missing. rlab (or
# slurm_job.sh) sets RLAB_RUN_DIR and RLAB_METRICS. STDP_JOBS simulations run at once.
# Writes into RLAB_RUN_DIR: runs.tsv, outputs/<grid>/<run>/ (the authors' files, command.txt,
# log.txt), simulator.sha256, stdp_curves.json, figures/, and the metrics.
set -euo pipefail

experiment_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd "$experiment_dir/../../.." && pwd)"
cd "$project_root"

config="$experiment_dir/config.yaml"
run_dir="${RLAB_RUN_DIR:?set RLAB_RUN_DIR to the run folder}"
export RLAB_METRICS="${RLAB_METRICS:-$run_dir/metrics.jsonl}"
spiking_home="${SPIKING_HOME:-$HOME/spiking-intel}"
simulator_dir="$spiking_home/lpl/spiking_simulations"
simulator="$simulator_dir/sim_lpl_stdp_protocol"
mk_spikes="$simulator_dir/mk_spikes.py"
jobs="${STDP_JOBS:-4}"
# As in build_simulator.sh: the HPC's libmpi refers to a library its login node lacks.
mpi_link_flags="${MPI_LINK_FLAGS:--Wl,--allow-shlib-undefined}"

check_sources() {
    local expected actual
    expected="$(sed -n 's/^ *official_commit: *//p' "$config")"
    actual="$(git -C "$spiking_home/lpl" rev-parse --short=12 HEAD)"
    if [[ "$actual" != "$expected" ]]; then
        echo "authors' repository is at $actual, config.yaml asks for $expected" >&2
        exit 1
    fi
    if [[ ! -f "$spiking_home/auryn/build/release/src/libauryn.a" ]]; then
        echo "no Auryn library in $spiking_home: run build_simulator.sh first" >&2
        exit 1
    fi
}

# The authors' Makefile rule (sim_%) with build_simulator.sh's paths; the flags are theirs.
build_simulator() {
    local include_flags optimisation_flags boost_libraries
    include_flags="-I$spiking_home/boost/include -I$spiking_home/auryn/src"
    include_flags+=" -I$spiking_home/auryn/dev/src -I.."
    optimisation_flags="-O3 -DNDEBUG -ffast-math -funsafe-math-optimizations"
    optimisation_flags+=" -march=native -mtune=native"
    boost_libraries="-lboost_program_options -lboost_serialization -lboost_mpi"
    boost_libraries+=" -lboost_system -lboost_filesystem"
    make -C "$simulator_dir" sim_lpl_stdp_protocol CC=mpicxx AURYNDIR="$spiking_home/auryn" \
        CFLAGS="-ansi -Wall -pipe -pedantic $optimisation_flags $include_flags" \
        LDFLAGS="$spiking_home/auryn/build/release/src/libauryn.a -L$spiking_home/boost/lib $boost_libraries $mpi_link_flags"
}

# One simulation in its own folder: mk_spikes.py writes spikes.ras and post_voltage.dat into
# the working directory, and the simulator reads them from there.
simulate_one() {
    local relative_dir="$1" spike_flags="$2" simulator_flags="$3"
    local out="$run_dir/$relative_dir"
    local -a spike_args simulator_args
    read -ra spike_args <<<"$spike_flags"
    read -ra simulator_args <<<"$simulator_flags"
    mkdir -p "$out"
    {
        echo "$python_bin $mk_spikes ${spike_args[*]}"
        echo "$simulator ${simulator_args[*]} --dir $out"
    } >"$out/command.txt"
    (
        cd "$out"
        "$python_bin" "$mk_spikes" "${spike_args[@]}"
        "$simulator" "${simulator_args[@]}" --dir "$out"
    ) >"$out/log.txt" 2>&1
}

run_all() {
    local running=0 failed=0
    while IFS=$'\t' read -r relative_dir spike_flags simulator_flags; do
        simulate_one "$relative_dir" "$spike_flags" "$simulator_flags" &
        running=$((running + 1))
        if ((running >= jobs)); then
            wait -n || failed=$((failed + 1))
            running=$((running - 1))
        fi
    done <"$run_dir/runs.tsv"
    while ((running > 0)); do
        wait -n || failed=$((failed + 1))
        running=$((running - 1))
    done
    if ((failed > 0)); then
        echo "$failed simulations failed; see outputs/*/*/log.txt" >&2
        exit 1
    fi
}

check_sources
if [[ ! -x "$simulator" ]]; then
    build_simulator
fi
mkdir -p "$run_dir"
sha256sum "$simulator" "$simulator_dir"/*.cpp "$simulator_dir"/*.h "$mk_spikes" \
    >"$run_dir/simulator.sha256"

# Records env.json, inputs.sha256.json, config.resolved.json and writes runs.tsv.
uv run --frozen python -m neuroscience_project.lpl.stdp_config --config "$config"
# The authors' mk_spikes.py needs only NumPy; the project's interpreter has it.
python_bin="$(uv run --frozen python -c 'import sys; print(sys.executable)')"
run_all

uv run --frozen python -m neuroscience_project.lpl.stdp_measure \
    --config "$config" --run-dir "$run_dir"
uv run --frozen python -m neuroscience_project.lpl.stdp_figures \
    --config "$config" --run-dir "$run_dir" --out "$run_dir/figures"
