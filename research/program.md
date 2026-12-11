# Research program

## Goal

Final project for Computational Neuroscience (course 20882): read Halvagal & Zenke (2023),
"The combination of Hebbian and predictive plasticity learns invariant object representations
in deep sensory networks" (*Nature Neuroscience* 26, 1906–1915), reproduce part of its results
with our own implementation, and present the paper and the reproduction in a 20-minute talk
followed by 10 minutes of questions.

In scope (plan: `experiments/reproduction-plan.md`; results: `experiments/results.md`):
- the single-neuron experiment: Fig. 2b, 2c and ED Fig. 8a, 8b;
- the CIFAR-10 layer-local VGG-11 network: ED Fig. 9a–d, with the LPL, Pred. off, Hebb. off,
  Decorr. off and LPL-shuffled conditions, plus supervised, random-init and pixel baselines;
- CIFAR-10 end-to-end LPL, end-to-end supervised and layer-local contrastive (Table 1);
- the IT swap experiment (Fig. 4), on CIFAR-10 and STL-10;
- the spiking network (Fig. 5c–h) and the STDP protocols (Fig. 6, ED Fig. 7), with the
  authors' simulator;
- MNIST toy digits (Supp. S4) and 3D Shapes (ED Figs 4–5);
- STL-10 layer-local (Fig. 3, the STL-10 column of Table 1);
- Extension #1 (STDP metaplasticity phase diagram) and Extension #2 (layer-local VICReg
  against layer-local LPL).

Scope note: the first scope (2026-11-28) was the single neuron and CIFAR-10 layer-local only.
It was expanded to the swap experiment and the spiking network on 2026-12-06, and to everything
else above on 2026-12-08/09 (decision log).

## Non-goals

- ImageNet-1k (not in Table 1): left out because of the HPC's disk and per-user quota limits.
- End-to-end ablations, end-to-end contrastive, STL-10 end-to-end and contrastive, the Table S2
  VGG-11 variants, ResNet and AlexNet conditions, and Supp. S3.
- Hyperparameter search: every value is the paper's or its code's (VICReg in Extension #2 uses
  its published default coefficients, untuned).

## Compute budget

- Toy: a laptop CPU (done, run r4 of card r0011).
- Conv net: originally 48 HPC slice-hours; run instead on Hugging Face Jobs H200 GPUs,
  18 runs of 800 epochs (≈ 45 min each), ≈ $100 in total including timing and one failed
  launch (decision log, 2026-12-05); seed 3 (6 runs, ≈ 2.7 h each) on the Bocconi HPC
  (2026-12-06), to match the paper's n = 4. Test evaluation on the laptop CPU.
- Everything added from 2026-12-06 on: the Bocconi HPC (per-user cap of 2 running jobs,
  12 CPUs and 2 GPU slices), as each run's `env.json` records.

## Open questions

- Our LPL last-layer participation ratio (34.2) is more than twice the paper's visual estimate
  (~14.5), and above Pred. off's (23.4), which reverses the paper's ordering. Measuring it as
  the paper's `eval.py` does (test images, batches of 256) gives the same numbers, so the split
  and the estimator are ruled out (`experiments/results.md` §2.5).
