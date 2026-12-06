"""Entry point of the spiking experiment, started by research/experiments/spiking/run.sh.

One process runs one (condition, seed): the authors' `sim_lpl_spiking` with the flags of their
run script, then the measurements of Fig. 5 on its last 100 s. Writes into the run folder
(`$RLAB_RUN_DIR`):
- `sim/`: Auryn's raw output (spikes, weights, rates); large, kept on the HPC only;
- `command.txt`: the simulator command line;
- `recording.npz`: the binned activity and inputs of the analysis window, the group-mean
  weights and the final inhibitory rate (`SpikingRecording`);
- `$RLAB_METRICS`: one JSON line with every scalar the criteria K1–K7 use;
- `config.resolved.json`, `env.json`, `inputs.sha256.json`, as the other experiments;
- `simulator.sha256.json`: hashes of the simulator's sources, binary and input files.
"""

import argparse
import json
import logging
import shlex
import subprocess
from pathlib import Path

from neuroscience_project.lpl.run_setup import start_run
from neuroscience_project.lpl.spiking_config import (
    SpikingCondition,
    SpikingConfig,
    load_spiking_config,
)
from neuroscience_project.lpl.spiking_export import load_recording
from neuroscience_project.lpl.spiking_measure import recording_metrics
from neuroscience_project.run_manifest import input_manifest
from neuroscience_project.tracking import MetricsWriter

log = logging.getLogger(__name__)

SIMULATOR_NAME = "sim_lpl_spiking"
SIMULATION_DIR_NAME = "sim"
COMMAND_FILE_NAME = "command.txt"
RECORDING_FILE_NAME = "recording.npz"
SIMULATOR_MANIFEST_FILE_NAME = "simulator.sha256.json"
# What a run depends on in the simulator folder: the binary, its sources, and the rate and
# connectivity files the authors' Makefile builds, which the binary reads at start.
SIMULATOR_FILE_PATTERNS = (SIMULATOR_NAME, "*.cpp", "*.h", "rates*.dat", "*.wmat")


def write_simulator_manifest(simulator_dir: Path, run_dir: Path) -> None:
    """Hash the simulator's files; it lives outside the project, so it gets its own record."""
    files = [path for pattern in SIMULATOR_FILE_PATTERNS for path in simulator_dir.glob(pattern)]
    manifest = input_manifest(files, simulator_dir)
    (run_dir / SIMULATOR_MANIFEST_FILE_NAME).write_text(json.dumps(manifest, indent=2) + "\n")


def simulate(
    config: SpikingConfig,
    condition: SpikingCondition,
    seed: int,
    simulator_dir: Path,
    run_dir: Path,
) -> Path:
    """Run the authors' simulator in its own folder; return the folder with its output."""
    simulation_dir = run_dir / SIMULATION_DIR_NAME
    simulation_dir.mkdir(parents=True, exist_ok=True)
    arguments = config.simulator_arguments(condition, seed, simulation_dir)
    command_line = shlex.join([str(simulator_dir / SIMULATOR_NAME), *arguments])
    (run_dir / COMMAND_FILE_NAME).write_text(command_line + "\n")
    log.info("running %s", command_line)
    subprocess.run(shlex.split(command_line), cwd=simulator_dir, check=True)
    return simulation_dir


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Spiking LPL network (Fig. 5), one run.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--condition", type=SpikingCondition, required=True)
    parser.add_argument("--seed", type=int, required=True)
    simulator_help = "the authors' spiking_simulations folder, built"
    parser.add_argument("--simulator-dir", type=Path, required=True, help=simulator_help)
    parser.add_argument("--smoke", action="store_true", help="the config's smoke cut")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    config = load_spiking_config(args.config)
    if args.smoke:
        config = config.for_smoke()
    if args.seed not in config.seeds:
        raise ValueError(f"seed {args.seed} is not one of the config's seeds {config.seeds}")
    simulator_dir = args.simulator_dir.resolve()
    run_dir = start_run(args.config, config)
    write_simulator_manifest(simulator_dir, run_dir)
    simulation_dir = simulate(config, args.condition, args.seed, simulator_dir, run_dir)
    recording = load_recording(simulation_dir, config)
    recording.save(run_dir / RECORDING_FILE_NAME)
    metrics = recording_metrics(recording, config.analysis)
    step = int(config.simulated_seconds)
    with MetricsWriter() as writer:
        writer.log(step, condition=args.condition, seed=args.seed, **metrics)
    log.info("%s seed %d: %s", args.condition, args.seed, metrics)


if __name__ == "__main__":
    main()
