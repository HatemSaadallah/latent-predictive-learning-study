---
id: r0004-map-figures-to-experiments-hypotheses
kind: reproduce
title: Map figures to experiments, hypotheses and deviations
playbook: generated-r0004-map-figures-to-experiments-hypotheses
step: check
status: done
gates:
  G4: pass
baseline: null
parent: workflow-f0001-computational-neuroscience-course-20882-final
links: []
bound_hash: 95090f04a6d1caba61fc16868a961ed6d1175af68d117564dea586fc99af0b35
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
Map figures to experiments, hypotheses and deviations: Map each target panel to the experiment, conditions, metric and seeds that will reproduce it. State each hypothesis and what result would falsify it. Set the compute budget and list every deviation from the paper (dataset, network size, epochs).

## Prerequisites
- Read the paper and supplement (task `r0002-read-the-paper-and-supplement`), checked and done before this one starts. Outputs: research/papers/halvagal-zenke-2023-notes.md.
