---
id: r0003-background-reading-for-the-talk
kind: reproduce
title: Background reading for the talk
playbook: generated-r0003-background-reading-for-the-talk
step: check
status: done
gates:
  G4: pass
baseline: null
parent: workflow-f0001-computational-neuroscience-course-20882-final
links: []
bound_hash: 29f2a9b4ccb847419d366530c0318a889c39017782a5bde61b5f727a40e60fdc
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
Read the paper and fix the scope: Pull the exact model, hyperparameters and target numbers out of the paper before writing any code.

## Substep
Background reading for the talk: Write short notes on the background: Hebbian learning, Oja and BCM, slow feature analysis and temporal slowness, predictive coding, self-supervised learning and representational collapse (BYOL, VICReg, Barlow Twins), invariance in the ventral stream, and Li & DiCarlo. Cite each source.

## Prerequisites
None: this substep can run alongside other ready substeps.
