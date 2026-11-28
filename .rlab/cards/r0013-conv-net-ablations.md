---
id: r0013-conv-net-ablations
kind: reproduce
title: Conv net ablations
playbook: generated-r0013-conv-net-ablations
step: work
status: plan
gates: {}
baseline: null
parent: workflow-f0001-computational-neuroscience-course-20882-final
links: []
bound_hash: null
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
Simulations: Each condition is run over at least 3 seeds with the same data and budget.

## Substep
Conv net ablations: No Hebbian term, no predictive term and no decorrelation term, 3 seeds each, at the same budget as full LPL.

## Prerequisites
- Smoke run and VRAM/time budget (task `r0010-smoke-run-and-vram-time`), checked and done before this one starts. Outputs: research/experiments/convnet/budget.md.
