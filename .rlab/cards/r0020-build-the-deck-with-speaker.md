---
id: r0020-build-the-deck-with-speaker
kind: reproduce
title: Build the deck with speaker notes
playbook: generated-r0020-build-the-deck-with-speaker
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
20-minute presentation: 

## Substep
Build the deck with speaker notes: Build the .pptx with the pptx skill, including my result figures and speaker notes timed to about 20 minutes. Export a PDF backup for Zoom screen-share and render the slides to check the layout.

## Prerequisites
- Schematics and paper-result slides (task `r0019-schematics-and-paper-result-slides`), checked and done before this one starts. Outputs: presentation/assets/.
- Results, claims and deviations (task `r0017-results-claims-and-deviations`), checked and done before this one starts. Outputs: research/experiments/results.md.
