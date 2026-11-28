---
id: r0005-python-environment-with-cuda-torch
kind: reproduce
title: Python environment with CUDA torch
playbook: generated-r0005-python-environment-with-cuda-torch
step: check
status: done
gates:
  G4: pass
baseline: null
parent: workflow-f0001-computational-neuroscience-course-20882-final
links: []
bound_hash: 2a08d6ae3699069b3ed701fe830c2b9a3c65511ef948a36b06b447536d11d2ea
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
Environment and data: 

## Substep
Python environment with CUDA torch: uv add the CUDA build of torch, plus torchvision, numpy and matplotlib. Add a helper that records the environment (uv.lock hash, torch and CUDA versions, driver, GPU) into each run's output. Keep the disk footprint small.

## Prerequisites
None: this substep can run alongside other ready substeps.
