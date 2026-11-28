---
id: r0021-prepare-for-the-10-minute
kind: reproduce
title: Prepare for the 10-minute Q&A
playbook: generated-r0021-prepare-for-the-10-minute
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
Prepare for the 10-minute Q&A: Write likely questions with short answers: biological plausibility of the stop-gradient and the decorrelation term, the link to BCM, the comparison with SSL methods, why collapse happens without the Hebbian term, and the limits and deviations of my reproduction.

## Prerequisites
- Results, claims and deviations (task `r0017-results-claims-and-deviations`), checked and done before this one starts. Outputs: research/experiments/results.md.
- Background reading for the talk (task `r0003-background-reading-for-the-talk`), checked and done before this one starts. Outputs: research/papers/background-notes.md.
