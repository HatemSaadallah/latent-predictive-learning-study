---
id: r0011-toy-runs-lpl-hebbian-only
kind: reproduce
title: "Toy runs: LPL, Hebbian-only, predictive-only"
playbook: generated-r0011-toy-runs-lpl-hebbian-only
step: check
status: done
gates:
  G2: pass
  G4: pass
baseline: null
parent: workflow-f0001-computational-neuroscience-course-20882-final
links: []
bound_hash: e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855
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
Simulations: Each condition is run over at least 3 seeds with the same data and budget.

## Substep
Toy runs: LPL, Hebbian-only, predictive-only: Three conditions, at least 5 seeds each (cheap). Log selectivity to the slow feature, output variance and collapse.

## Prerequisites
- Single-neuron synthetic experiment (task `r0008-single-neuron-synthetic-experiment`), checked and done before this one starts. Outputs: src/neuroscience_project/lpl/toy.py, research/experiments/toy/config.yaml, research/experiments/toy/run.sh.
