# Commit-ID map: history rewrite of 2026-12-06

On 2026-12-06 the public history was rewritten (git filter-repo --replace-text) to remove the
student ID and the HPC's internal address from every commit; every file's final content is
unchanged. Commit IDs changed. Run logs, `GIT_REVISION` files, HPC snapshot folders
(`code-<id>`) and the decision log cite the old IDs; this table gives the new one for each.

| old | new | subject |
|---|---|---|
| `1931194` | `a14f738` | Slurm job script for conv-net runs on the Bocconi HPC |
| `1bdaffa` | `417e434` | Keep shell scripts LF so they run on Linux from a Windows checkout |
| `1dc87e5` | `b7cafb2` | Finish substep: LPL objective and layer-local training step |
| `22e9e0e` | `78f619b` | Swap experiment: bias-free pretraining config, Adam state in checkpoints, pre-registration |
| `24107a4` | `59a0677` | Refactor code structure for improved readability and maintainability |
| `28a7820` | (removed) | Replace the student ID and the HPC's internal address with placeholders: nothing left to replace |
| `3af93c8` | `d9533bd` | Finish substep: Map figures to experiments, hypotheses and deviations |
| `4eb453d` | `89b263f` | Link the Hugging Face collection, model and dataset |
| `567e8e4` | `5e1eae9` | Finish substep: Single-neuron synthetic experiment |
| `5a56541` | `561a362` | Finish substep: Toy figures |
| `5df15ca` | `4db4de1` | Finish substep: Toy runs: LPL, Hebbian-only, predictive-only |
| `6461f8a` | `9b04d73` | Swap experiment stages 2-3: canvas, dense layer, swap exposures, selectivity, figure and verdicts |
| `742b9c9` | `8528fe2` | Finish substep: Small layer-local conv net and probes |
| `81c1be8` | `cb3afc6` | Add Nour Jennane as co-author of the talk and notes |
| `84b5a6a` | `f4d1700` | Remove rlab configuration file from the project |
| `8865108` | `9a8464e` | Finish substep: Talk outline and time budget |
| `afb958d` | `5ba7d80` | MIT licence; link the public runs dataset |
| `b157e9f` | `e2ab44c` | Fourth seed and paper-matched measurements (n = 4, test-set ED 9c-d) |
| `c1ad3ba` | `29df2b3` | Update rlab's workflow and project records |
| `c45598f` | `c6f467e` | Finish substep: Read the paper and supplement |
| `c86d73f` | `f4f9089` | Results, talk deck and Q&A prep for the LPL reproduction |
| `e977fc3` | `c051e8d` | Finish substep: Schematics and paper-result slides |
| `eca72c5` | `4bb0c6a` | Finish substep: CIFAR-10 split and augmentation pipeline |
| `fb2550f` | `0513385` | Swap: pre-registered results (W1/W4 falsified), figure and verdicts; post-hoc dense-stage diagnostic |
| `fcaafb5` | `89b7f9e` | Slurm job: stud QoS, 6 CPUs so two jobs fit the per-user limit |

# History rewrite of 2026-12-11 (`37e57a7..HEAD`)

**Why.** Sixteen `shapes3d/runs/*/metrics.jsonl` files, added after `37e57a7`, recorded
checkpoint paths under an HPC home directory that contains a 7-digit student ID. Scrubbing
them at HEAD alone would have left the ID in earlier commits, so every commit after `37e57a7`
was rewritten and folded into one commit carrying the scrubbed files.

**What stayed intact.** Every commit up to and including `37e57a7` is unchanged, so the
commits that froze pre-registered criteria keep their IDs: `d9533bd`, `78f619b`, `c484727`,
`32b05b0`, `ed2d119` and `37e57a7`.

**What changed.** The four commits after `37e57a7` (3D Shapes runs, Extension #2 results,
STL-10 Fig. 3, 3D Shapes test-split figures) no longer exist; their content is in the commit
that follows `37e57a7`. The decision log cites those steps by run record instead of commit ID.
The `.rlab/` workflow folder was removed at HEAD.
