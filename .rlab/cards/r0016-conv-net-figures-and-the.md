---
id: r0016-conv-net-figures-and-the
kind: reproduce
title: Conv net figures and the one-time test evaluation
playbook: generated-r0016-conv-net-figures-and-the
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
Analysis and results: 

## Substep
Conv net figures and the one-time test evaluation: Plot per-layer probe accuracy, dimensionality and dead units for each condition (mean ± sd over seeds). Then run the test-set probe once on the final models. Make a table set side by side with the paper's numbers.

## Prerequisites
- Conv net with full LPL (task `r0012-conv-net-with-full-lpl`), checked and done before this one starts.
- Conv net ablations (task `r0013-conv-net-ablations`), checked and done before this one starts.
- Conv net baselines (task `r0014-conv-net-baselines`), checked and done before this one starts.
