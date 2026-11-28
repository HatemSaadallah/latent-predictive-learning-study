---
id: r0006-cifar-10-split-and-augmentation
kind: reproduce
title: CIFAR-10 split and augmentation pipeline
playbook: generated-r0006-cifar-10-split-and-augmentation
step: check
status: done
gates:
  G4: pass
baseline: null
parent: workflow-f0001-computational-neuroscience-course-20882-final
links: []
bound_hash: a6b5f819aa981e9aabaecc88f13a69155a3d2bf93c37cbf1cb17d4e8d4e86912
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
CIFAR-10 split and augmentation pipeline: Download CIFAR-10 to data/ (gitignored). Make a seeded, fixed 45k/5k train/val split from the train set and keep the official test set for the end. Build the two-view augmentation pipeline that the paper uses as its stand-in for temporal transitions. Audit the splits for overlap.

## Prerequisites
- Python environment with CUDA torch (task `r0005-python-environment-with-cuda-torch`), checked and done before this one starts. Outputs: src/neuroscience_project/envinfo.py.
- Map figures to experiments, hypotheses and deviations (task `r0004-map-figures-to-experiments-hypotheses`), checked and done before this one starts. Outputs: research/experiments/reproduction-plan.md.
