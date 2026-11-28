---
id: r0010-smoke-run-and-vram-time
kind: reproduce
title: Smoke run and VRAM/time budget
playbook: generated-r0010-smoke-run-and-vram-time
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
Implement LPL: 

## Substep
Smoke run and VRAM/time budget: Run 1-2 short epochs to choose the batch size and precision that fit 8 GB, and measure time per epoch. Check that metrics reach $RLAB_METRICS. Fix the epoch count so the whole sweep fits the budget in reproduction-plan.md.

## Prerequisites
- Small layer-local conv net and probes (task `r0009-small-layer-local-conv-net`), checked and done before this one starts. Outputs: src/neuroscience_project/lpl/convnet.py, src/neuroscience_project/lpl/probe.py, research/experiments/convnet/run.sh.
