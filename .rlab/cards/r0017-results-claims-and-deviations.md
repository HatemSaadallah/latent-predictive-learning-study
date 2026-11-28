---
id: r0017-results-claims-and-deviations
kind: reproduce
title: Results, claims and deviations
playbook: generated-r0017-results-claims-and-deviations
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
Results, claims and deviations: Write the results, stating which hypotheses held and which failed. Tie every number to its run and aggregate, flag differences that fall inside the seed noise, and list every deviation from the paper.

## Prerequisites
- Toy figures (task `r0015-toy-figures`), checked and done before this one starts. Outputs: research/experiments/toy/figures/.
- Conv net figures and the one-time test evaluation (task `r0016-conv-net-figures-and-the`), checked and done before this one starts. Outputs: research/experiments/convnet/figures/, research/experiments/convnet/results.md.
