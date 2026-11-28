---
id: r0007-lpl-objective-and-layer-local
kind: reproduce
title: LPL objective and layer-local training step
playbook: generated-r0007-lpl-objective-and-layer-local
step: check
status: done
gates:
  G3: pass
  G4: pass
baseline: null
parent: workflow-f0001-computational-neuroscience-course-20882-final
links: []
bound_hash: a4adf565816b9e056d4a3468fffef9a534c14a10da5f6e0fe33f7a5e66caf203
questions: []
budget_hours: null
---
Computational Neuroscience (course 20882) final project on Halvagal & Zenke (2023), The combination of Hebbian and predictive plasticity learns invariant object representations in deep sensory networks (Nature Neuroscience).
Requirements are in the attached course PDF: read the paper thoroughly, implement a model from the paper and simulate it to reproduce some (not all) of its figures, then prepare a 20-minute presentation (background, main results, my own simulation results) given over Zoom, followed by 10 minutes of questions.
Compute: one laptop RTX 4060 (8 GB), so keep the networks and datasets small. Python with uv.

Attached local files:
- /home/hatem/Downloads/FinalProjects (1).pdf

## Workflow
Reproduce Halvagal & Zenke (2023) LPL: single-neuron + small conv net, and a 20-min talk

## Major step
Implement LPL: 

## Substep
LPL objective and layer-local training step: Implement the LPL loss terms (predictive, Hebbian variance, decorrelation) with switchable coefficients for the ablations, and enforce layer-locality with detach. Add pytest tests: no gradient flows between layers; each term vanishes when its coefficient is 0; the variance term pushes small-variance outputs up.

## Prerequisites
- Map figures to experiments, hypotheses and deviations (task `r0004-map-figures-to-experiments-hypotheses`), checked and done before this one starts. Outputs: research/experiments/reproduction-plan.md.
- Python environment with CUDA torch (task `r0005-python-environment-with-cuda-torch`), checked and done before this one starts. Outputs: src/neuroscience_project/envinfo.py.
