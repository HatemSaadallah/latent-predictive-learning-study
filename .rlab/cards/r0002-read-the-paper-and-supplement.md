---
id: r0002-read-the-paper-and-supplement
kind: reproduce
title: Read the paper and supplement
playbook: generated-r0002-read-the-paper-and-supplement
step: check
status: done
gates:
  G4: pass
baseline: null
parent: workflow-f0001-computational-neuroscience-course-20882-final
links: []
bound_hash: d225323b0855c544e060dac1c6c433211f9313ad224a367fdd1f87d403e607b2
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
Read the paper and supplement: Read the Nature Neuroscience paper, its Methods and supplement, and the bioRxiv version. Extract the LPL rule (predictive term, Hebbian variance term, decorrelation term, stop-gradient, layer-local objective), the single-neuron synthetic-input setup, the conv-net architecture, augmentations, optimiser and hyperparameters, and the exact numbers and panels of the target figures. Note the official code repo, if any.

## Prerequisites
None: this substep can run alongside other ready substeps.
