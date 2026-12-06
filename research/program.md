# Research program

## Goal

Final project for Computational Neuroscience (course 20882): read Halvagal & Zenke (2023),
"The combination of Hebbian and predictive plasticity learns invariant object representations
in deep sensory networks" (*Nature Neuroscience* 26, 1906–1915), reproduce part of its results
with my own implementation, and present the paper and the reproduction in a 20-minute talk
followed by 10 minutes of questions.

Reproduced (plan: `experiments/reproduction-plan.md`):
- the single-neuron experiment: Fig. 2b, 2c and ED Fig. 8a, 8b;
- the CIFAR-10 layer-local VGG-11 network: ED Fig. 9a–d, with the LPL, Pred. off, Hebb. off,
  Decorr. off and LPL-shuffled conditions, plus supervised, random-init and pixel baselines.

## Non-goals

- STL-10 (Fig. 3, the STL-10 column of Table 1), the IT swap experiment (Fig. 4), spiking
  networks (Figs 5–6), 3D Shapes and the end-to-end variants: shown as paper results only.
- Hyperparameter search: every value is the paper's or its code's.

## Compute budget

- Toy: a laptop CPU (done, run r4 of card r0011).
- Conv net: originally 48 HPC slice-hours; run instead on Hugging Face Jobs H200 GPUs,
  18 runs of 800 epochs (≈ 45 min each), ≈ $100 in total including timing and one failed
  launch (decision log, 2026-12-05); seed 3 (6 runs, ≈ 2.7 h each) on the Bocconi HPC
  (2026-12-06), to match the paper's n = 4. Test evaluation on the laptop CPU.

## Open questions

- Our LPL last-layer participation ratio (34.2) is more than twice the paper's visual estimate
  (~14.5), and above Pred. off's (23.4), which reverses the paper's ordering. Measuring it as
  the paper's `eval.py` does (test images, batches of 256) gives the same numbers, so the split
  and the estimator are ruled out (`experiments/results.md` §2.5).
