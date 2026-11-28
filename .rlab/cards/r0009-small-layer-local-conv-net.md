---
id: r0009-small-layer-local-conv-net
kind: reproduce
title: Small layer-local conv net and probes
playbook: generated-r0009-small-layer-local-conv-net
step: check
status: done
gates:
  G3: pass
  G4: pass
baseline: null
parent: workflow-f0001-computational-neuroscience-course-20882-final
links: []
bound_hash: 52d0088a2dac2ac9980defc91facd3d1dd1e5cb1723f5eafce9337954ef87709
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
Small layer-local conv net and probes: Build a small VGG-style conv net trained greedily or in parallel per layer with LPL. Add a per-layer linear-probe evaluation on the val split, plus representation metrics (participation-ratio dimensionality, fraction of dead units, augmentation invariance). A config flag selects the ablation.

## Prerequisites
- LPL objective and layer-local training step (task `r0007-lpl-objective-and-layer-local`), checked and done before this one starts. Outputs: src/neuroscience_project/lpl/rule.py, tests/test_lpl_rule.py.
- CIFAR-10 split and augmentation pipeline (task `r0006-cifar-10-split-and-augmentation`), checked and done before this one starts. Outputs: src/neuroscience_project/lpl/data.py, research/datasets/cifar10-split.md.
