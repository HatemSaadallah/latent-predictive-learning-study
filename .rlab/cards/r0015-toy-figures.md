---
id: r0015-toy-figures
kind: reproduce
title: Toy figures
playbook: generated-r0015-toy-figures
step: check
status: done
gates:
  G4: pass
baseline: null
parent: workflow-f0001-computational-neuroscience-course-20882-final
links: []
bound_hash: 835c6eed817d60d4d53f984d6288df52bedd14fd4e32673cd2f69fdcfb25b149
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
Toy figures: Reproduce the single-neuron panels with the spread across seeds and compare them with the paper qualitatively. Plot with the dataviz skill.

## Prerequisites
- Toy runs: LPL, Hebbian-only, predictive-only (task `r0011-toy-runs-lpl-hebbian-only`), checked and done before this one starts.
