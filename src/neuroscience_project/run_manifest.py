"""The exact inputs of a run, hashed into the run folder before anything trains.

rlab's run record hashes the card's own run.sh. When that script delegates to a shared
experiment (its run.sh, YAML config and the package code), those files must be hashed too,
or the record cannot show which configuration and implementation a run actually used.
"""

import json
from pathlib import Path

from neuroscience_project.envinfo import sha256_file

MANIFEST_FILE_NAME = "inputs.sha256.json"


def input_manifest(files: list[Path], project_root: Path) -> dict[str, str]:
    """sha256 of every file, keyed by its path relative to the project root."""
    root = project_root.resolve()
    manifest: dict[str, str] = {}
    for path in sorted({file.resolve() for file in files}):
        manifest[path.relative_to(root).as_posix()] = sha256_file(path)
    return manifest


def write_input_manifest(run_dir: Path, files: list[Path], project_root: Path) -> Path:
    target = run_dir / MANIFEST_FILE_NAME
    manifest = input_manifest(files, project_root)
    target.write_text(json.dumps(manifest, indent=2) + "\n")
    return target
