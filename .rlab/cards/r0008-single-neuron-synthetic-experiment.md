---
id: r0008-single-neuron-synthetic-experiment
kind: reproduce
title: Single-neuron synthetic experiment
playbook: generated-r0008-single-neuron-synthetic-experiment
step: check
status: done
gates:
  G3: pass
  G4: pass
baseline: null
parent: workflow-f0001-computational-neuroscience-course-20882-final
links: []
bound_hash: 35a16c24dbba63bc5a5c5d8b2f98911bf3353dce8ba406b968cf6ac1ab705d82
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
Single-neuron synthetic experiment: Build the synthetic input generator from the paper's single-neuron figure (slow vs fast/high-variance features) and the single-neuron training loop. Use a pydantic config and a run.sh entry point, and log weights and feature selectivity over time.

## Prerequisites
- LPL objective and layer-local training step (task `r0007-lpl-objective-and-layer-local`), checked and done before this one starts. Outputs: src/neuroscience_project/lpl/rule.py, tests/test_lpl_rule.py.
