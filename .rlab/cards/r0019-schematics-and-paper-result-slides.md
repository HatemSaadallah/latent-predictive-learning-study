---
id: r0019-schematics-and-paper-result-slides
kind: reproduce
title: Schematics and paper-result slides
playbook: generated-r0019-schematics-and-paper-result-slides
step: check
status: done
gates:
  G4: pass
baseline: null
parent: workflow-f0001-computational-neuroscience-course-20882-final
links: []
bound_hash: 22e1297dad23a69f3cbee5bba9af2c5abfa7f59dca9a46db8d82f28cb464f0ce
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
20-minute presentation: 

## Substep
Schematics and paper-result slides: Draw the LPL rule schematic (predictive, Hebbian and decorrelation terms; layer-local) and the background diagrams. Choose the paper panels to show, with citations.

## Prerequisites
- Talk outline and time budget (task `r0018-talk-outline-and-time-budget`), checked and done before this one starts. Outputs: presentation/outline.md.
