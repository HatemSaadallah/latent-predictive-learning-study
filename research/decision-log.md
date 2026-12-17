# Decision log

Everything that shaped this project, newest at the bottom. Early entries were written automatically by the rlab workflow tool (since removed); later entries record the researchers' and agents' decisions and why.

## 2026-11-27

- 22:37 · rlab `r0003-background-reading-for-the-talk`: The checker failed it (verdict 003): failed with 1 findings
- 23:42 · rlab `r0002-read-the-paper-and-supplement`: Finished step `work`; handed to the independent checker
- 23:42 · rlab `r0003-background-reading-for-the-talk`: Finished step `work`; handed to the independent checker
- 23:43 · agent `r0005-python-environment-with-cuda-torch`: Use torch 2.14.1+cu126 / torchvision 0.29.1+cu126 from the PyTorch cu126 index (explicit uv index), not torch 2.6.0+cu124. — because The NVIDIA 550 driver natively supports CUDA 12.4, and the newest cu124 torch build is 2.6.0. CUDA 12.x minor-version compatibility lets cu126 run on driver 550. Verified on the RTX 4060 (sm_89): torch.cuda.is_available() is True, and a conv forward/backward and a 1024x1024 matmul ran on the GPU. Fallback if a kernel ever fails on the driver: switch the index to cu124 and torch 2.6.0.
- 23:43 · agent `r0005-python-environment-with-cuda-torch`: Pin Python 3.12 (.python-version) and restrict the uv lock to linux x86_64 via tool.uv.environments. — because 3.12 has cu126 wheels for torch and torchvision, while uv would otherwise pick 3.14. All work runs on this one Linux laptop, so resolving for other platforms only bloats the lock.
- 23:43 · agent `r0005-python-environment-with-cuda-torch`: Installed with a temporary uv cache on /data (hardlinked into .venv), then deleted it; the env is 6.5 GB, all in .venv, and nothing large went to the home disk. — because The home disk (holding ~/.cache/uv) had 4.6 GB free, and a cross-filesystem install would have copied ~6 GB of wheels there as well. The size is torch's required CUDA wheels (nvidia-* 3.6 GB, torch 1.7 GB, triton 0.9 GB), which cannot be dropped without losing the CUDA build. Rebuilding .venv will re-download them.
- 23:43 · agent `r0005-python-environment-with-cuda-torch`: envinfo writes a typed env.json into $RLAB_RUN_DIR (or --run-dir / cwd): uv.lock sha256, Python/platform, torch/torchvision/numpy versions, torch CUDA runtime, cuDNN, cuda_available, NVIDIA driver (nvidia-smi), and GPUs (name, compute capability, memory). — because rlab's run record already holds git rev, the nvidia-smi line and the lock hash, but it runs outside Python. Only the training process can see which torch/CUDA/cuDNN build it loaded and whether it reached the GPU. A missing nvidia-smi or driver is recorded as null so CPU-only runs remain valid; a missing uv.lock raises, because the run would not be reproducible.
- 23:43 · rlab `r0005-python-environment-with-cuda-torch`: Finished step `work`; handed to the independent checker
- 23:43 · researcher `r0002-read-the-paper-and-supplement`: Set this agent to run on Codex (was Claude)
- 23:43 · researcher `r0002-read-the-paper-and-supplement`: Set this agent to run on Claude (was Codex)
- 23:43 · researcher `r0002-read-the-paper-and-supplement`: Set this agent to run on Codex (was Claude)
- 23:43 · researcher `r0002-read-the-paper-and-supplement`: Set this agent to run on Claude (was Codex)

## 2026-11-28

- 14:02 · rlab `r0003-background-reading-for-the-talk`: The checker passed it (verdict 004): passed with 1 findings
- 14:03 · rlab `r0005-python-environment-with-cuda-torch`: The checker failed it (verdict 001): failed with 2 findings
- 14:03 · rlab `r0003-background-reading-for-the-talk`: The checker passed it (verdict 004): passed with 2 findings
- 14:03 · rlab `r0003-background-reading-for-the-talk`: Committed the substep's work as 85cd74e
- 14:03 · rlab `r0005-python-environment-with-cuda-torch`: The checker failed it (verdict 001): failed with 1 findings
- 14:03 · rlab `r0002-read-the-paper-and-supplement`: The checker failed it (verdict 003): failed with 2 findings
- 14:05 · rlab `r0002-read-the-paper-and-supplement`: The checker passed it (verdict 003): passed with 1 findings
- 14:05 · agent `r0005-python-environment-with-cuda-torch`: Keep validation evidence in research/evidence/r0005-python-environment-with-cuda-torch/, produced by scripts/verify_env.sh. The script records each command's full output and exit status (set -euo pipefail, no pipes hiding status), plus env.json, cuda_check.json and sources.sha256. The GPU smoke test is now a tested module (neuroscience_project.cudacheck) comparing CUDA against the CPU. — because Checker 001 could not reach the GPU and found no retained proof of CUDA execution or of the gates passing. The CPU comparison makes the CUDA check a correctness test, not just "it ran". The run on 2026-11-28 passed every check: conv weight-grad relative error 2.5e-5, matmul 3.1e-7, 11/11 pytest PASSED with no GPU skips, pyright 0 errors. nvidia-smi is queried in fields-only form because the default table lists local process paths.
- 14:05 · rlab `r0005-python-environment-with-cuda-torch`: Finished step `work`; handed to the independent checker
- 14:06 · rlab `r0005-python-environment-with-cuda-torch`: The checker passed it (verdict 002): passed with 1 findings
- 14:06 · rlab `r0005-python-environment-with-cuda-torch`: Committed the substep's work as 32b2126
- 14:07 · researcher `r0004-map-figures-to-experiments-hypotheses`: Answered “Which paper panels should the reproduction target? (STL-10 Fig. 3, 3D Shapes ED Figs 4–5, the IT swap Fig. 4 and the spiking net Figs 5–6 would be background slides only in every option.)”: Toy + CIFAR layer-local (Recommended)
- 14:08 · researcher `r0004-map-figures-to-experiments-hypotheses`: Answered “What total GPU budget should the CIFAR-10 sweep fit in? It is 6 trained conditions (LPL, Pred. off, Hebb. off, Decorr. off, shuffled, supervised) × 3 seeds = 18 runs. My unmeasured guess for the full VGG-11 is ~4 h per run at the paper's 800 epochs (~72 h total), or ~30 min per run at 100 epochs. r0010 will measure the real time and set the epoch count to fit whatever you choose.”: we have hpc ssh <student-id>@<hpc-login>
- 14:08 · researcher `r0004-map-figures-to-experiments-hypotheses`: Answered “The HPC at <student-id>@<hpc-login> isn't set up as an rlab compute target yet (~/.config/rlab/targets.toml doesn't exist), and I don't know its GPUs, scheduler or quota. May I SSH in once, read-only, to check them (hostname, nvidia-smi, sinfo/squeue or qstat, module avail, disk quota) so the budget is based on real numbers? I won't submit jobs or copy any data.”: Yes, probe it read-only
- 14:09 · researcher `r0004-map-figures-to-experiments-hypotheses`: Answered “The HPC probe found: Slurm partition `stud` with MIG slices of 80 GB data-centre GPUs (4g.40gb, 3g.40gb, one 7g.80gb; exact model unknown without a job), student QoS = max 2 GPUs and 2 running jobs at a time, 24 h wall limit, 12 CPUs, no uv installed, queue currently busy. With 18 CIFAR runs (6 conditions × 3 seeds), what total GPU budget should the plan fit, and where should it run?”: HPC, ~48 slice-hours (Recommended)
- 14:10 · researcher `r0004-map-figures-to-experiments-hypotheses`: Answered “With the HPC budget (~48 slice-hours), which conv net should the CIFAR-10 runs use? Card r0009 currently says "small VGG-style"; the paper uses the VGG-11 conv stack (8 blocks, 64→512 channels, ~9.2 M params, no BN). Any reduction is listed as a deviation.”: Full VGG-11 conv stack (Recommended)
- 14:10 · researcher `r0004-map-figures-to-experiments-hypotheses`: Answered “How many seeds per CIFAR-10 condition? The paper reports n = 4 (mean ± s.e.m.); the cards say 3. Within the fixed ~48 slice-hours, more seeds means fewer epochs per run (6 trained conditions: 18 runs at 3 seeds ≈ 2.7 slice-h each; 24 runs at 4 seeds ≈ 2.0 slice-h each). The toy experiment uses the paper's 10 seeds either way, since it's cheap.”: 3 seeds (Recommended)
- 14:11 · researcher `r0004-map-figures-to-experiments-hypotheses`: Answered “How should CIFAR-10 be split for pretraining and for the linear probe? The paper's code pretrains on 40k and fits the probe on a separate 10k validation split, then tests it on the official 10k test set. Card r0006 says 45k/5k. The test set is used once, at the end, in every option.”: Paper's 40k/10k (Recommended)
- 14:14 · agent `r0004-map-figures-to-experiments-hypotheses`: Scope (researcher's answer): reproduce Fig. 2b, 2c and ED Fig. 8a/8b (single neuron) and ED Fig. 9a–d on CIFAR-10, layer-local only (LPL, Pred. off, Hebb. off, Decorr. off, LPL shuffled, plus supervised layer-local, random-init and pixel baselines). The full VGG-11 conv stack, 3 seeds per condition, the paper's 40k/10k CIFAR-10 split, and ~48 HPC MIG 4g.40gb slice-hours. STL-10, end-to-end, the contrastive baseline, IT swap, SNN and 3D Shapes are background only. — because Asked with ask_user on 2026-11-28. These answers override r0006's 45k/5k split, r0009's 'small VGG-style net' and r0010's 8 GB laptop target.
- 14:14 · agent `r0004-map-figures-to-experiments-hypotheses`: Conv-net predictive term follows the official code: symmetric F.mse_loss(z1, z2), with gradients into both views and no stop-gradient. The toy keeps the stop-gradient, as its notebook does. ε, the constant factors, the LR warmup/cosine and grayscale augmentation also follow the code, and decorrelation follows the erratum. — because The published numbers (Table 1, ED Fig. 9) were produced by the code. The two augmented views are exchangeable, so the symmetric form is what was actually tested.
- 14:14 · agent `r0004-map-figures-to-experiments-hypotheses`: Epoch rule: r0010 times an epoch on a 4g.40gb slice and sets E = min(800, floor(2.0 h / t_epoch)), rounded down to a multiple of 25, the same for all 18 runs. The 10-epoch warmup is kept and the cosine runs over E epochs. If E < 100 or batch 1024 pairs does not fit, stop and ask the researcher. — because 40 of the 48 slice-hours go to 18 production runs (≤2.2 h each including evaluation) and 8 go to smoke tests, probes and reruns. Shrinking the network, batch or seeds belongs to the researcher.
- 14:15 · agent `r0004-map-figures-to-experiments-hypotheses`: Evaluation protocol: the final per-block probe is fit on all 10k val images and scored once on test. Monitoring uses a fixed 8k/2k val sub-split. Activity, participation ratio (per batch of 256) and dead-unit fraction are computed on the 10k val images, not on test as eval.py does. Hebb-off PR is reported as undefined, not 0. — because The paper's text names the validation set for activity, and the project rule is that test is touched once. The official code scores test during training (SSLEvalCallback) and in eval.py.
- 14:15 · agent `r0004-map-figures-to-experiments-hypotheses`: Pre-registered criteria: the toy uses χ ≥ 0.65 for 'selective' and ≤ 0.05 for 'not selective' (σ_y 0.910/1.099 and P 0.449–0.551 not judged). Conv-net differences are claimed only if they exceed a stated margin (5–15 pp, PR ≤ 3, activity < 1% of LPL) and hold for every seed. The headline number is judged against 59.4 ± 3 pp. — because The thresholds come from the paper's read-offs in the notes (χ ceiling ≈ 0.72, drop between grid points, ED Fig. 9 values) with margins for figure-reading error. With n = 3, requiring all-seed agreement guards against claiming differences that are inside the seed noise.
- 14:15 · agent `r0004-map-figures-to-experiments-hypotheses`: Error bands: toy panels follow the plotting code (±1 s.d. for Fig. 2b and ED Fig. 8a/b even though the ED Fig. 8 captions say SEM; ±SEM for Fig. 2c), labelled on each panel. Conv figures show mean ± s.d. with seed points; tables also give s.e.m. next to the paper's n = 4 s.e.m. Toy seeds are 0–9 and conv seeds 0–2. — because The published curves show what the code plotted. Card r0016 asks for s.d., and with n = 3 an s.e.m. would overstate precision. The notebook's repetitions were unseeded, so we record our own seeds.
- 14:15 · rlab `r0004-map-figures-to-experiments-hypotheses`: Finished step `work`; handed to the independent checker
- 14:16 · rlab `r0004-map-figures-to-experiments-hypotheses`: The checker failed it (verdict 001): failed with 1 findings
- 14:16 · agent `r0018-talk-outline-and-time-budget`: Talk outline uses 18 main slides (A 1–5 = 5:00, B 6–11 = 7:00, C 12–16 = 6:00, D 17–18 = 2:00) plus 3 untimed backup slides for the Q&A, with per-slide times, cumulative checkpoints and ~130 spoken words/min as the speaker-notes budget. — because The playbook asks for 15–18 slides with those section minutes. 18 is the upper end: section B has four distinct paper results (toy, deep nets, IT swap, spiking net), and section C needs separate readout and collapse slides to show the ablations. Backups (ED Fig. 8, paper-vs-code differences, compute) give r0021 material without using talk time.
- 14:16 · agent `r0018-talk-outline-and-time-budget`: In the outline, the IT swap (Fig. 4) and the spiking network (Figs 5–6) are paper-only slides (1:00 and 0:30), and the spiking slide is the first thing to cut if the talk runs long. Section C is never cut. — because The researcher's r0004 scope answer limits the reproduction to the toy and CIFAR-10 layer-local experiments, so these parts are background. The course brief requires my own simulation results, so overruns come out of the paper-results section.
- 14:16 · agent `r0018-talk-outline-and-time-budget`: The slides for my results (13–17) describe what each will show, not what it will find. Each names the card that supplies its figure or numbers (r0015, r0016, r0017), and the outline has explicit rules for missing or contrary results. — because No reproduction run exists yet (r0008–r0017 are still at plan). Writing expected outcomes into the outline would presuppose the results.
- 14:16 · rlab `r0018-talk-outline-and-time-budget`: Finished step `work`; handed to the independent checker
- 14:16 · researcher `r0004-map-figures-to-experiments-hypotheses`: Answered “The checker requires your approval of the evaluation metrics before they count as pre-registered. Proposed primary metrics: (toy) selectivity χ = |mean z at x=+1 − mean z at x=−1| / (z_max − z_min) on 10k fresh points, and mean |z| over training for Fig. 2c; (CIFAR-10) linear-probe test accuracy per block (probe fit on the 10k val split, scored once on test), with participation-ratio dimensionality and mean activity per block on the val split as secondary metrics. Do you approve these metrics?”: Approve as proposed (Recommended)
- 14:17 · researcher `r0004-map-figures-to-experiments-hypotheses`: Answered “Proposed pass/fail cutoffs for the single-neuron panels (10-seed mean at each grid point): "selective" = χ ≥ 0.65 (paper ≈ 0.73, theoretical ceiling ≈ 0.72), "not selective" = χ ≤ 0.05. Grid points right at the paper's transition (σ_y 0.910 and 1.099; P 0.449–0.551) are reported but not judged. Fig. 2c at σ_y = 1, mean |z| over the last 1 000 steps: LPL in [2.9, 3.9] (fixed point 3.43), Hebb. off < 0.05, Pred. off > 1.0. ED Fig. 8a's high-noise dip is descriptive only (endpoint within ±0.15 of the paper's ≈ 0.57). Do you approve these cutoffs?”: Approve as proposed (Recommended)
- 14:17 · researcher `r0004-map-figures-to-experiments-hypotheses`: Answered “Proposed pass/fail cutoffs for the CIFAR-10 hypotheses (last block = block 8, test accuracy from the single final evaluation): C1 LPL beats both the pixel probe and the random-init net by > 5 pp; C1q headline LPL accuracy within 59.4 ± 3 pp of the paper (a miss at reduced epochs is reported as "not reproduced at E epochs"); C2 block 4 − block 1 ≥ 15 pp and block 8 within 5 pp of the best block; C3 Hebb. off: activity < 1 % of LPL's at every block and accuracy ≤ 15 %; C4 Decorr. off: PR ≤ 3, activity ≥ 10 % of LPL's, accuracy ≤ LPL − 15 pp; C5 Pred. off: accuracy ≤ LPL − 15 pp, PR > LPL's, best block ≤ 4 and block 8 ≥ 5 pp below it; C6 shuffled ≤ LPL − 10 pp; C7 supervised > LPL (sanity). Do you approve these cutoffs?”: Approve as proposed (Recommended)
- 14:17 · rlab `r0018-talk-outline-and-time-budget`: The checker passed it (verdict 001): passed with 2 findings
- 14:17 · rlab `r0018-talk-outline-and-time-budget`: Committed the substep's work as 8865108
- 14:19 · researcher `r0004-map-figures-to-experiments-hypotheses`: Answered “How should seeds be aggregated when deciding whether a CIFAR-10 difference is real (3 seeds per condition)? Proposed: a difference is claimed only if it exceeds the stated margin in the means AND holds for every seed (worst seed of the better condition > best seed of the worse one); otherwise it is reported as within seed noise. Toy criteria use the 10-seed mean at each grid point. Figures show mean ± s.d. with each seed as a point; tables also give s.e.m.”: All-seed separation (Recommended)
- 14:19 · agent `r0004-map-figures-to-experiments-hypotheses`: Evaluation criteria approved by the researcher (four ask_user answers after check 001). Metrics as proposed: χ, Fig. 2c |z|, per-block probe test accuracy primary, PR and activity on val secondary, dead-unit fraction diagnostic only. Toy cutoffs T1–T5/T4b as proposed. CIFAR cutoffs C1–C7, C1q (59.4 ± 3 pp) and C5b as proposed. Seed rule: all-seed separation. — because Check 001 found that the plan presented agent-chosen metric thresholds as pre-registered without the researcher's approval. Metric decisions belong to the researcher. The plan §0 and §2 now record the approval.
- 14:19 · rlab `r0004-map-figures-to-experiments-hypotheses`: Finished step `work`; handed to the independent checker
- 14:21 · rlab `r0004-map-figures-to-experiments-hypotheses`: The checker passed it (verdict 002): passed with 1 findings
- 14:21 · rlab `r0004-map-figures-to-experiments-hypotheses`: Committed the substep's work as 3af93c8
- 14:23 · agent `r0006-cifar-10-split-and-augmentation`: CIFAR-10 split is 40 000 pretrain / 10 000 val (not this card's 45k/5k), made exactly as pl_bolts 0.5.0 does it: torch.randperm(50 000) with torch.Generator().manual_seed(42), first 40 000 = pretrain, last 10 000 = val; the val split is cut once into 8 000 probe-fit / 2 000 probe-eval for monitoring with a second randperm(10 000) seeded 42. The index arrays' sha256 are frozen in data.py and checked every time the split is built. — because The researcher chose the paper's 40k/10k split on 2026-11-28 (r0004 ask_user, recorded in the reproduction plan §0/§1.2), which overrides r0006's 45k/5k. Reusing pl_bolts' exact random_split call (seed 42) gives the paper's split under the torch version that ran it, if randperm's CPU stream is unchanged between torch 1.11 and 2.14 (not verifiable here without installing torch 1.11; D-E2). The frozen hashes make a silent change in torch's RNG fail loudly instead of quietly moving images between splits.
- 14:23 · agent `r0006-cifar-10-split-and-augmentation`: Download CIFAR-10 with torchvision's CIFAR10(download=True) from the official Toronto URL (cifar-10-python.tar.gz, MD5-checked by torchvision) into data/cifar10/, rather than an `rlab data pull hf:` copy. — because It is the same source and loader pl_bolts used for the paper, so the image order and train-set indexing that the seed-42 split refers to are identical. A Hugging Face parquet copy could reorder images, which would silently change the split. CIFAR-10 has no formal licence. The dataset page (cs.toronto.edu/~kriz/cifar.html) asks users to cite Krizhevsky (2009), and the researcher already chose CIFAR-10 in r0004.
- 14:30 · agent `r0019-schematics-and-paper-result-slides`: r0019: draw all schematics in code (matplotlib, src/neuroscience_project/slides/), rebuilt by `uv run python -m neuroscience_project.slides.build_assets`, with one Okabe-Ito colour per LPL term on every slide: predictive blue #0072B2, Hebbian vermillion #D55E00, decorrelation green #009E73. — because Drawing in code makes the figures reproducible and checkable by the code gate. The palette is colour-blind safe and survives Zoom compression. Using the same colours throughout lets slides 5-7 and 18 refer back to slide 6.
- 14:30 · agent `r0019-schematics-and-paper-result-slides`: r0019 paper panels: ED Fig. 9b alone (not Fig. 3c or ED Fig. 9a-b) plus Table 1 with its footnote for slide 9; full ED Fig. 9a-d for slide 15; Fig. 2a-c for slide 8; Fig. 4a-c for slide 10; Fig. 6a (STDP window) for slide 11; Fig. 5a-h and ED Fig. 8a-b kept as backups. — because My conv-net reproduction is on CIFAR-10, so the paper's CIFAR-10 panels (ED Fig. 9) are the right comparison, not the STL-10 Fig. 3. Panel a's rotated tick labels overlap the "c" panel letter, so a clean a-b crop is impossible; I crop b alone and use the full figure where c-d are needed. Slide 11 has 30 s, and an STDP window reads at a glance while Fig. 5 needs explaining. The Table 1 footnote shows the error-bar type (s.e.m., n = 4).
- 14:30 · agent `r0019-schematics-and-paper-result-slides`: r0019 LPL schematic equations: journal L_pred with stop-gradient (written ∝ because constants differ), journal L_Hebb = -(1/M) Σ log σ², and the erratum form of L_decorr (mean squared off-diagonal covariance), λ1 = 1, λ2 = 10. — because The printed Eq. 6 is wrong per the official erratum, and the code uses the corrected form (notes §1.2, discrepancy 1). The constant factors differ between the journal, the SI and the code, so L_pred is shown up to a constant. The missing stop-gradient in the code is left for backup slide B2.
- 14:30 · agent `r0019-schematics-and-paper-result-slides`: r0019: verified the background citations before they go on slides. Rust & DiCarlo 2010, DiCarlo & Cox 2007, Hung et al. 2005 and Földiák 1991 were checked by web lookup (DOIs recorded). Yamins 2014, Li & DiCarlo 2008, Wiskott & Sejnowski 2002, Oja 1982, BCM 1982, SimCLR, VICReg and Jing 2022 were checked against the paper's own reference list. The list is in presentation/assets/README.md. — because The r0018 outline flagged these as written from memory and required a check in r0019. Paper panels are cropped unaltered from the checksum-verified article PDF under CC BY 4.0, with a credit line per panel in panels.json.
- 14:30 · rlab `r0019-schematics-and-paper-result-slides`: Finished step `work`; handed to the independent checker
- 14:34 · agent `r0007-lpl-objective-and-layer-local`: In lpl/rule.py, a loss term whose coefficient is 0 is skipped (not computed) and reported as an exact zero tensor, instead of being computed and multiplied by 0. — because 0 × an undefined term is NaN. The single neuron (M = 1) has no off-diagonal covariance, so its decorrelation term is 0/0, and a collapsed Hebb-off layer can give non-finite values. The official code always computes every term and multiplies by the coefficient. That is harmless there because the conv net has M ≥ 64, and the toy notebook never calls decorrelation. Skipping gives the same loss and gradients whenever the term is finite (tested against the hand-weighted sum of the other terms).
- 14:34 · agent `r0007-lpl-objective-and-layer-local`: rule.py exposes the predictive term's two modes as TemporalTarget. SYMMETRIC_VIEWS (conv net, default) uses mse(z1, z2) with gradient into both views and Hebb/decorr averaged over both views. STOP_GRADIENT_PAST (toy) uses mse(z_now, z_past.detach()) with Hebb/decorr on z_now only. The variance ε is a config field: 1e-4 for the net (default), 1e-8 for the toy. — because This follows the plan's D-C1/D-C4/D-C5: models/module.py loss_step for the conv net, and the toy notebook's trainer(), which applies hebbian_loss to y_next only and detaches y. Tying the Hebb/decorr view choice to the mode reproduces both official codes exactly, without a second flag.
- 14:34 · agent `r0007-lpl-objective-and-layer-local`: Layer locality is a model-agnostic layer_local_forward(blocks, x). It records z = global average pool of each block's output (identity for 2-D outputs) and passes block_output.detach() to the next block. Per-block losses are summed and stepped with one optimiser. The shuffled control is an optional positive_permutation that reorders the second view in the predictive term only, shared by all layers within a step. — because This mirrors VGG11Encoder.forward (pool, then detach) and LPL.loss_step (one randperm per step for --shuffle_positives, applied only to the pull loss). r0009 builds the VGG-11 blocks and r0008 the single Linear neuron, and both reuse this step. Tests show that a deeper loss leaves earlier blocks with no gradient and that each block's gradient under the summed loss equals that of its own loss. A mutation check (removing the detach) makes both tests fail.
- 14:34 · rlab `r0007-lpl-objective-and-layer-local`: Step `work` was refused: gate G3 (Lint) failed: `uv run pyright` failed: /data/neuroscience-project/tests/test_lpl_data.py:60:34 - error: Argument of type "range" cannot be assigned to parameter "dataset" of type "Dataset[_T@random_split]" in function "random_split" | /data/neuroscience-project/tests/test_lpl_data.py:100:30 - error: Argument of type "Image | Unknown" cannot be assigned to parameter "view" of type "Tensor" in function "unnormalize" | /data/neuroscience-project/tests/test_lpl_data.py:110:18 - error: Cannot access attribute "shape" for class "Image" | /data/neuroscience-project/tests/test_lpl_data.py:111:24 - error: Argument of type "Image | Unknown" cannot be assigned to parameter "input" of type "Tensor" in function "equal" | /data/neuroscience-project/tests/test_lpl_data.py:111:31 - error: Argument of type "Image | Unknown" cannot be assigned to parameter "other" of type "Tensor" in function "equal" | /data/neuroscience-project/tests/test_lpl_data.py:112:39 - error: Argument of type "Image | Unknown" cannot be assigned to parameter "view" of type "Tensor" in function "unnormalize" | /data/neuroscience-project/tests/test_lpl_data.py:112:71 - error: Argument of type "Image | Unknown" cannot be assigned to parameter "view" of type "Tensor" in function "unnormalize" | Type "Image | Unknown" is not assignable to type "Tensor" | "Image" is not assignable to "Tensor" (reportArgumentType) | 7 errors, 0 warnings, 0 informations
- 14:36 · rlab `r0007-lpl-objective-and-layer-local`: Step `work` was refused: gate G3 (Lint) failed: `uv run pyright` failed: /data/neuroscience-project/tests/test_lpl_data.py:132:40 - error: "object*" is not iterable | "__iter__" method not defined (reportGeneralTypeIssues) | 1 error, 0 warnings, 0 informations
- 14:37 · agent `r0006-cifar-10-split-and-augmentation`: The two-view pipeline is rebuilt in torchvision 0.29 to follow simclr_transforms.py step by step: RandomResizedCrop(32), flip 0.5, ColorJitter(0.8, 0.8, 0.8, 0.2) at p 0.8, grayscale 0.2, then Gaussian blur (kernel 3, σ ~ U(0.1, 2)) at p 0.5, ToTensor and the pl_bolts CIFAR-10 normalisation. Blur is torchvision's GaussianBlur instead of cv2, and the code's third "online" view is dropped. The eval transform is Resize(35) → CenterCrop(32) → normalise. — because These match the plan's §1.2 and deviations D-C8/D-E3. torchvision's blur builds the same normalised exp(−x²/2σ²) kernel with reflect-101 borders, as cv2 does by default, and draws its randomness from torch rather than np.random. That makes it reproducible under the DataLoader generator; the only difference is uint8 rounding. The online view fed the paper's online probe callback, which scored test every epoch; the plan replaces it with the val-only monitoring probe (D-C10). The eval resize is int(32 + 3.2) = 35 with the default bilinear interpolation: the code does not pass interpolation=3, despite its docstring.
- 14:37 · agent `r0006-cifar-10-split-and-augmentation`: Seeding helpers in data.py: loader_generator(seed) is passed as the DataLoader generator, and seed_data_loader_worker re-seeds NumPy and Python's random from each worker's torch seed. The split seeds (42, and 42 for the 8k/2k monitoring sub-split) are constants kept apart from the run seed. — because All augmentation randomness comes from torch's RNG, and each DataLoader worker's torch seed comes from the loader generator. A run seed therefore fixes shuffling and every view. Reseeding NumPy/random guards against any future transform that uses them. The split must not change with the run seed (plan §1.2), so its seeds are fixed constants. The sub-split seed value is arbitrary; 42 keeps it in line with pl_bolts.
- 14:38 · rlab `r0007-lpl-objective-and-layer-local`: Finished step `work`; handed to the independent checker
- 14:39 · rlab `r0007-lpl-objective-and-layer-local`: The checker failed it (verdict 001): failed with 2 findings
- 14:40 · agent `r0007-lpl-objective-and-layer-local`: Fixed check 001. layer_local_losses now reads the blocks into a tuple once, so a one-shot iterator such as iter(ModuleList) or model.children() feeds both views. layer_local_step raises ValueError when every coefficient is 0. lpl_layer_loss still returns an exact zero loss for that setting. — because Check 001 found two defects. A one-shot iterator ran out during the first view's forward pass, so the strict zip raised ValueError (major). With all coefficients at 0 the loss is a constant with no gradient graph, so backward crashed (minor). A run that trains on nothing is a configuration error, so it is rejected with a clear message rather than stepped as a no-op. Regression tests cover both: the iterator test fails when the tuple() is removed.
- 14:40 · rlab `r0007-lpl-objective-and-layer-local`: Finished step `work`; handed to the independent checker
- 14:41 · rlab `r0007-lpl-objective-and-layer-local`: The checker passed it (verdict 002): passed with 1 findings
- 14:41 · rlab `r0007-lpl-objective-and-layer-local`: Committed the substep's work as 1dc87e5
- 14:50 · agent `r0008-single-neuron-synthetic-experiment`: The toy simulator in lpl/toy.py runs all 353 runs of a seed together: Fig. 2b 3×50, ED 8a 3×50, ED 8b 50 and Fig. 2c 3. Weights are an (R, 2) tensor and inputs (R, 200, 2). Each gradient rule's per-run loss is rule.lpl_layer_loss (STOP_GRADIENT_PAST, ε = 1e-8, decorrelation off) under torch.vmap, followed by one autograd call on the summed loss and a manual SGD step w ← w − lr·(∇ + 0.15·w). Oja's rule is the notebook's manual update in the same tensor. Initial weights are U(−1/√2, 1/√2), as nn.Linear(2, 1) initialises them. — because 3 530 separate notebook-style loops of 10 000 Python steps would take hours, while one tensor step advances every run at once. Runs share no weights, so the gradient of the summed loss is each run's own gradient. tests/test_lpl_toy.py replays the notebook's trainer (nn.Linear + torch SGD + nn.MSELoss + its hebbian_loss, and the manual Oja step) on the same 30-step input sequence for all four rules at σ_y = 0.1, 1 and 10 with P = 0.3. The weights match to rtol 1e-5. Two mutations (symmetric MSE instead of the stop-gradient, and no weight decay in the reference) both make it fail. Reusing rule.py keeps the toy on the already-checked LPL loss.
- 14:50 · agent `r0008-single-neuron-synthetic-experiment`: Toy seeding: seeds 0–9 run one after another. Each seed calls random.seed, numpy.random.seed and torch.manual_seed, and gives the simulation its own torch.Generator(seed) for the initial weights, the initial chains and every training draw. A second generator, seeded seed + 1000, draws the validation sets: 10 000 balanced points per run, fixed for the whole run. — because Plan §1.1 asks for explicit seeds 0–9 (D-C14) and a separate recorded seed stream for validation. Two consequences of drawing all runs from one stream are deviations from the notebook. First, a run's random draws depend on which other runs share the batch: they are deterministic given the config and seed, but not identical to running that run alone. Second, validation sets are drawn per run rather than shared across the rules at a grid point. Neither changes the expected χ or the seed statistics the criteria use; they only change the realised noise.
- 14:50 · agent `r0008-single-neuron-synthetic-experiment`: The toy config runs on the CPU (device: cpu), with one shared step count of 10 000 for every run. A validator requires steps ≥ int(100 · max σ_y), the notebook's max(10 000, int(100 σ_y)) rule. A full run (10 seeds × 353 runs × 10 000 steps) is estimated at ~5 min on CPU and ~2.5 min on the RTX 4060. This was extrapolated from a 500-step benchmark of one seed (1.49 s CPU, 0.76 s CUDA), not measured on a full run. — because Both estimates are far inside the plan's ≤ 2 h toy budget (§3), so nothing needs cutting. The CPU gives bitwise-repeatable runs, and it leaves the single local GPU slot (max_local_gpu = 1) free for the conv-net work. CPU and CUDA generators give different random streams, so the device is part of the frozen config.
- 14:50 · agent `r0008-single-neuron-synthetic-experiment`: Toy logging. $RLAB_METRICS gets the time course of Fig. 2c's single-point runs every 100 steps (train/<panel>/<rule>/<grid>/{w_x, w_y, cos_x, selectivity, activity, output_variance}), plus one row per seed with every run's final values under final/<panel>/<rule>/<grid>/…, including window_activity, the mean |z| over the last 1 000 steps. All 353 runs' weights, χ, activity and output variance every 100 steps go to trajectories.npz (seed × snapshot × run) in the run folder, with the run table. Activity at a snapshot is mean_b |z(t)| of that step's forward pass before the update, as the notebook records it. — because rlab claims aggregate one key over the rows of one run's metrics.jsonl. One final row per seed therefore makes `agg: mean` the 10-seed mean the criteria T1–T5 use, recomputable by rlab. T3 needs the exact mean over the last 1 000 steps, not 10 samples of it. Putting every run's 101 snapshots into JSON lines would be ~100 MB on a nearly full disk, so the full trajectories go into a compressed npz for the figure card r0015 instead.
- 14:51 · agent `r0006-cifar-10-split-and-augmentation`: Keep the official CIFAR-10 test set and the val split unchanged despite the near-duplicates the audit finds. Report the pixel-space counts as lower bounds (correlation ≥ 0.95: val→pretrain 71, test→pretrain 62, test→val 18; identical images: 0 for every pair). Leave a duplicate-free re-test (ciFAIR-10) as an option for the researcher, not planned. — because The card and plan fix the official test set, and the paper used it as-is. Near-duplicates are a known CIFAR-10 property: Barz & Denzler (2020) estimate 3.3% of test images have one in the train set. They may change absolute accuracies and the differences between conditions, by an unknown amount (corrected after check 001; the earlier text claimed equal impact). Swapping in a different evaluation set is a data decision that belongs to the researcher.
- 14:53 · agent `r0008-single-neuron-synthetic-experiment`: In the toy metrics, a fully collapsed neuron (w = 0) gets no cos_x and no selectivity key in that row, because both are undefined (0/0). Its w_x, w_y, activity and output variance are still logged. — because The Codex second-opinion review found that a Hebb.-off neuron trained for longer than 10 000 steps can underflow to w = 0, and cos_x would then raise ZeroDivisionError and abort the run. Writing NaN would make metrics.jsonl invalid JSON, and writing 0 would fake a measured "not selective". The plan already says undefined values are reported as undefined, not as 0 (D-C11). A test covers it.
- 14:54 · rlab `r0008-single-neuron-synthetic-experiment`: Finished step `work`; handed to the independent checker
- 14:55 · rlab `r0008-single-neuron-synthetic-experiment`: The checker failed it (verdict 001): failed with 2 findings
- 14:56 · agent `r0008-single-neuron-synthetic-experiment`: Correction to the toy timing decision: the CPU 1.49 s and CUDA 0.76 s numbers, and the estimates of ~5 min CPU and ~2.5 min GPU drawn from them, are withdrawn. They came from an unrecorded benchmark. The timing basis is now the recorded smoke run r0008/r1. It ran through run.sh on the frozen research/experiments/toy/config.yaml, in its smoke setting of 1 seed × 353 runs × 1 000 steps on CPU, and logged seed_seconds = 3.51 s with env.json. Scaling linearly to 10 seeds × 10 000 steps gives about 351 s, roughly 6 min, for the full run. That is an extrapolation, not a measurement. No CUDA timing is claimed. — because Check 001 (major) found that the earlier numbers had no recorded metrics or environment: direct simulate_seed calls with shell overrides had bypassed run.sh. r1 records the timing as JSONL metrics from the frozen config, together with its environment (env.json, the run.json git revision, the uv.lock hash and the GPU). The per-step cost is constant, because every step does the same tensor work and snapshots come every 100 steps, so the cost scales linearly with steps and seeds. Even several times the estimate is well inside the plan's ≤ 2 h toy budget, and the CPU choice stands for the reasons recorded earlier.
- 14:56 · agent `r0008-single-neuron-synthetic-experiment`: Added research/experiments/r0008-single-neuron-synthetic-experiment/run.sh as a thin wrapper that execs research/experiments/toy/run.sh. I also raised the toy smoke setting from 300 to 1 000 steps (activity_window 100) and made simulate_seed send the step-0 snapshot to the logging callback. — because rlab only launches research/experiments/<card-id>/run.sh, so the shared toy/run.sh and config.yaml could not be run as a recorded rlab run without the wrapper. r0011 needs the same pattern. With 1 000 smoke steps, the recorded timing covers a tenth of a full seed rather than 3 %. The step-0 fix answers check 001's minor finding: metrics now start with the initial weights and selectivity. r1 confirms that its first metrics row is step 0, and the entry-point test asserts it.
- 14:57 · rlab `r0008-single-neuron-synthetic-experiment`: Finished step `work`; handed to the independent checker
- 14:58 · agent `r0006-cifar-10-split-and-augmentation`: Correction to the earlier near-duplicate entry. The audit now uses only a flip-aware pixel-correlation search (the raw RMS search was dropped) and adds within-split and val_eval→val_fit comparisons. Candidates at corr ≥ 0.95: val→pretrain 83, test→pretrain 79, test→val 20, val_eval→val_fit 1, pretrain→pretrain 317, val→val 18, test→test 20. These are unreviewed candidates, not lower bounds. The test and val splits remain unchanged. — because The data-auditor subagent found the following problems with the first version, and I agreed with each. The RMS thresholds (1/4/8) were far below the smallest observed distance (13.0), so they were zero by construction. The correlation counts had not been reviewed and missed mirrored copies. There was no within-split search. I reviewed all 24 test→val pairs by eye (test_val_candidates.png): most look like the same photo, a few do not. The pixel search finds ~1% of test images, which is well under Barz & Denzler's 3.3%, so it misses many. The reasons for keeping the official test set are unchanged (see the earlier entry).
- 14:58 · rlab `r0008-single-neuron-synthetic-experiment`: The checker passed it (verdict 002): passed with 1 findings
- 14:58 · rlab `r0008-single-neuron-synthetic-experiment`: Committed the substep's work as 567e8e4
- 14:59 · rlab `r0006-cifar-10-split-and-augmentation`: Finished step `work`; handed to the independent checker
- 14:59 · agent `r0011-toy-runs-lpl-hebbian-only`: r0011 runs the unchanged, already-checked toy experiment (research/experiments/toy/config.yaml + run.sh from r0008) through a thin wrapper research/experiments/r0011-toy-runs-lpl-hebbian-only/run.sh, at full setting: 10 seeds (0–9) × 10 000 steps. The card's three conditions are the Fig. 2c rules lpl, pred_off (Hebbian-only) and hebb_off (predictive-only) at σ_y = 1, P = 0; the same run also produces the Fig. 2b / ED 8a / ED 8b sweeps that r0015 needs. — because The plan (§1.1, §5 item 5) assigns the toy runs to r0011 on the shared frozen config; rlab only launches research/experiments/<card>/run.sh, so the wrapper is the same pattern r0008 used. 10 seeds exceeds the card's ≥5 and is the plan's pre-registered seed count (D-C14). All conditions share the same data generator per seed, step count and learning rate, so the "same data and budget" requirement holds. A smoke run r1 (1 seed × 1 000 steps, exit 0) checked the wrapper before the full run r2.
- 14:59 · agent `r0011-toy-runs-lpl-hebbian-only`: For the card's three logged quantities: selectivity to the slow feature = χ (Eq. 9) per run; output variance = var_b z(t) per run; collapse = the pre-registered T3 measure window_activity (mean |z| over the last 1 000 steps), with Hebb.-off counted as collapsed if < 0.05. No new collapse flag was added to the code. — because These three are already logged by the checked r0008 code (train/fig2c/<rule>/00/{selectivity, output_variance, activity} every 100 steps and final/.../window_activity per seed). The collapse threshold is the researcher-approved T3 criterion, so using it avoids inventing a new metric or editing frozen code.
- 15:00 · rlab `r0006-cifar-10-split-and-augmentation`: The checker failed it (verdict 001): failed with 2 findings
- 15:01 · agent `r0006-cifar-10-split-and-augmentation`: Retract the claim that CIFAR-10 near-duplicates affect every condition equally. cifar10-split.md §4 and the 14:51 log entry now say that near-duplicates may change absolute accuracies and the comparisons between conditions, by an unknown amount. The official test set stays unchanged. — because Check 001 (major) was right that shared splits do not imply equal bias. Different representations and baselines can gain differently from near-copies, and the audit measured only image similarity, not model behaviour. The same reasoning removes the softer claim that near-copies in pretrain "matter less". The check also found the evidence summary has 12 checks, not 13; that is corrected.
- 15:01 · rlab `r0006-cifar-10-split-and-augmentation`: Finished step `work`; handed to the independent checker
- 15:02 · rlab `r0006-cifar-10-split-and-augmentation`: The checker passed it (verdict 002): passed with 0 findings
- 15:02 · rlab `r0006-cifar-10-split-and-augmentation`: Committed the substep's work as eca72c5
- 15:03 · rlab `r0019-schematics-and-paper-result-slides`: The checker passed it (verdict 001): passed with 1 findings
- 15:03 · rlab `r0019-schematics-and-paper-result-slides`: Committed the substep's work as e977fc3
- 15:09 · agent `r0011-toy-runs-lpl-hebbian-only`: r0011's result.md claims only the Fig. 2c conditions (10-seed mean/min/max of window_activity, selectivity and output variance from r2). It claims no Hebbian-only vs LPL difference in output variance, because the seed ranges overlap, and it flags that χ stays high for the collapsed predictive-only neuron because χ is scale-invariant. — because The plan's all-seed separation rule allows a claimed difference only if every seed separates; here Hebbian-only's lowest seed is below LPL's highest. The predictive-only weights shrink to ~1e-8 but keep |cos_x| ≈ 1 in every seed, so χ (which divides by the output range) reads ~0.73 despite collapse. r0015 needs to show activity next to χ. The sweep panels in the same run are left to r0015 to judge.
- 15:09 · rlab `r0011-toy-runs-lpl-hebbian-only`: Finished step `work`; handed to the independent checker
- 15:11 · rlab `r0011-toy-runs-lpl-hebbian-only`: The checker failed it (verdict 001): failed with 1 findings
- 15:13 · agent `r0011-toy-runs-lpl-hebbian-only`: Change to the checked r0008 toy method (src/neuroscience_project/lpl/toy.py): the rules at one grid point of one panel now form a data group. Every random draw is made once per group and copied to its runs: the initial weights, initial chains, crossover draws, per-step x jitter and y noise, and the validation set. So LPL, Hebbian-only and predictive-only (and Oja in the sweeps) at the same (panel, σ_y, P) and seed get bit-identical inputs and the same starting weights. Different grid points and panels still get independent draws. Config and run.sh are unchanged. This supersedes the r0008 note that validation sets were drawn per run. — because Check 001 of r0011 (major) found that each run drew its own noise rows from the shared generator, so the conditions saw different data and the card's same-data requirement was not met. With shared draws, the conditions differ only in the update rule, a paired design. Sharing the initial weights too removes the one other random difference, which the notebook's separate nn.Linear inits had. Groups are keyed by (panel, grid index), not by the σ_y value, so float equality is never relied on. New tests assert identical training inputs at every step, identical validation points and identical initial weights across the rules at a grid point. Two of them fail on the previous code. The notebook-replay test still passes to rtol 1e-5. r0011 runs r1 and r2 used the old sampling and are superseded by the new runs; r0008's smoke run r1 was also made with the old sampling.
- 15:16 · agent `r0009-small-layer-local-conv-net`: r0009 builds the full VGG-11 conv stack (8 blocks, 9 220 480 parameters), not the "small VGG-style net" the card's wording asks for. — because The researcher chose the full VGG-11 conv stack in the reproduction plan §0, which explicitly overrides r0009's "small VGG-style net" wording.
- 15:16 · agent `r0009-small-layer-local-conv-net`: Blocks are trained in parallel (summed per-block losses with detached block outputs, one Adam optimiser), not greedily block by block; no greedy mode is implemented. — because The card allows either. The official code and the plan §1.2 train all blocks in parallel, which is what produced ED Fig. 9.
- 15:16 · agent `r0009-small-layer-local-conv-net`: One config flag `condition` (lpl, pred_off, hebb_off, decorr_off, lpl_shuffled, supervised, random_init, pixels) selects the ablation or baseline. research/experiments/convnet/run.sh takes it as its first argument (seeds optional after it), so every condition shares one frozen config.yaml. — because Downstream cards r0012–r0014 run every condition at the same budget; one shared config prevents the conditions drifting apart, and listing seeds lets the 2-job HPC limit split them across jobs.
- 15:16 · agent `r0009-small-layer-local-conv-net`: Linear probe as in eval.py / pl_bolts 0.5.0 LogisticRegression: nn.Linear, Adam lr 1e-3, 20 epochs, batch 512 in fixed order (no shuffling), mean cross-entropy, no regularisation, raw unstandardised features; probe init seeded with the run seed in a forked RNG. — because eval.py's DataLoader has no shuffle and its feature standardisation is commented out; matching it keeps our accuracies comparable to the paper. Forking the RNG keeps monitoring from shifting the training run's random stream.
- 15:16 · agent `r0009-small-layer-local-conv-net`: Participation ratio is computed per consecutive batch of 256 val images in loader order, including the last partial batch of 16, then averaged over batches where it is defined. Batches with zero variance are skipped and their share is logged as dim_pr_defined_frac_l{k}; if none is defined, dim_pr_l{k} is left out of the row. — because This matches eval.py's per-batch PR (bounded by 256, with drop_last off), and the plan reports a silent block's PR as undefined rather than 0 (D-C11).
- 15:17 · agent `r0009-small-layer-local-conv-net`: Augmentation invariance (not in the paper) is 1 − Σ_i mean_n (z1−z2)² / (2 Σ_i Var(z_i)). z1 and z2 are block responses to two SimCLR views of each of the 10k val images, and Var pools both views. The views are drawn with seed + 2000, so they are the same at every monitoring point and in every condition of a seed. The metric is undefined (left out) for a silent block. — because The card asks for an invariance metric without defining it. This one is 1 for identical responses and about 0 when the two views are no more alike than unrelated images, and it is scale-free, so blocks and conditions with different activity levels compare. It is a diagnostic only; the plan's judged criteria do not use it.
- 15:17 · agent `r0009-small-layer-local-conv-net`: Training losses are logged as batch-size-weighted epoch means per block and term (one metrics row per epoch), not per step. A non-finite training loss stops the run with an error. — because This matches the code's on_epoch logging and keeps metrics files small on a nearly full disk (about 32k rows × 32 values per run otherwise). A NaN would make the rest of the run meaningless and must not be logged silently.
- 15:17 · agent `r0009-small-layer-local-conv-net`: Monitoring runs at epoch 0, every 25 epochs and at the final epoch. It fits the probe on val_fit (8k) and scores it on val_eval (2k) for all 8 blocks; PR, mean activity, dead fraction and invariance use all 10k val images. The final weights are saved to checkpoints/<condition>-seed<seed>.pt for r0016's one-time test probe. No test data is loaded in this code. — because r0012 asks for per-layer val probe accuracy during training, not just block 8 (plan §1.2 named block 8 only). The 8 probes cost seconds on GPU. The test set stays untouched until r0016 (D-C10).
- 15:17 · agent `r0009-small-layer-local-conv-net`: No mixed-precision flag yet: training runs in fp32 with cuDNN defaults (benchmark off). The bf16 option is left to r0010, which owns the precision choice. — because The plan §3 allows bf16 only after r0010's fp32-vs-bf16 comparison, and the variance/log/covariance terms must stay fp32, which needs a change to the rule's forward path. Adding that untested here would put unused code in front of the checker.
- 15:23 · rlab `r0009-small-layer-local-conv-net`: Finished step `work`; handed to the independent checker
- 15:23 · rlab: Committed rlab's workflow and settings as c1ad3ba
- 15:23 · rlab `r0002-read-the-paper-and-supplement`: Committed the substep's work as c45598f
- 15:25 · rlab `r0009-small-layer-local-conv-net`: The checker failed it (verdict 001): failed with 2 findings
- 15:26 · agent `r0011-toy-runs-lpl-hebbian-only`: result.md now takes every claim from r4 (shared-draw code, 10 seeds) and lists r1/r2 as superseded runs with no claims. With paired data it reports a descriptive, all-seed-separated difference: Hebbian-only output variance is higher than LPL's (lowest Hebbian-only seed above highest LPL seed). This replaces the earlier "no difference" statement drawn from the unpaired r2. — because Check 001 required rerunning the three conditions on identical data and regenerating the report. Under the approved seed rule the r2 comparison overlapped, but r4's paired comparison separates in every seed. The margin is narrow and the comparison was not pre-registered, so it is reported as descriptive. T3 holds in r4 for all three conditions, as it did in r2.
- 15:26 · rlab `r0011-toy-runs-lpl-hebbian-only`: Finished step `work`; handed to the independent checker
- 15:27 · rlab `r0011-toy-runs-lpl-hebbian-only`: The checker passed it (verdict 002): passed with 0 findings
- 15:27 · rlab `r0011-toy-runs-lpl-hebbian-only`: Committed the substep's work as 5df15ca
- 15:27 · agent `r0009-small-layer-local-conv-net`: The probe's init is drawn from a private torch.Generator: the Linear is built on the meta device, then given nn.Linear's default kaiming-uniform/uniform draws. The invariance views reseed only the CPU default generator inside fork_rng. Neither path calls torch.manual_seed any more. — because Check 001: torch.manual_seed also reseeds CUDA, which fork_rng(devices=[]) does not restore. Every monitoring step therefore reset the CUDA stream that lpl_shuffled draws its permutations from. The CUDA regression tests in tests/test_lpl_monitor_rng.py now show that probe fitting and monitoring leave the CUDA permutations and the CPU stream unchanged. The probe weights are identical to the old seeded nn.Linear init.
- 15:27 · agent `r0009-small-layer-local-conv-net`: Every conv-net run writes inputs.sha256.json before training. It holds the sha256 of convnet/config.yaml, convnet/run.sh, reproduction-plan.md, uv.lock and every .py module of the package, keyed by project-relative path, next to config.resolved.json. — because Check 001 (minor): rlab's config_hash covers only the card's wrapper run.sh, which delegates to the shared experiment. The manifest records which configuration and implementation a run actually used, even while the working tree is uncommitted.
- 15:28 · researcher `r0008-single-neuron-synthetic-experiment`: Set this agent to run on Codex (was Claude)
- 15:28 · researcher `r0008-single-neuron-synthetic-experiment`: Set this agent to run on Claude (was Codex)
- 15:29 · agent `r0009-small-layer-local-conv-net`: Bitwise reproducibility is not enforced: cudnn.deterministic stays off. Two identical smoke runs (r1, r2) match exactly before any weight update; after 5 Adam steps their losses and val metrics differ by at most 1.2e-4 relative. — because Deterministic cuDNN kernels slow the convs down, and the remaining differences are numerical, far below the seed-to-seed spread the criteria rely on. r0010 can revisit this when it times the HPC slice.
- 15:29 · rlab `r0009-small-layer-local-conv-net`: Finished step `work`; handed to the independent checker
- 15:31 · rlab `r0009-small-layer-local-conv-net`: The checker passed it (verdict 002): passed with 0 findings
- 15:31 · rlab `r0009-small-layer-local-conv-net`: Committed the substep's work as 742b9c9
- 15:35 · agent `r0015-toy-figures`: The r0015 toy figures are drawn from r0011's run r4 (trajectories.npz) with no new run. Before drawing, the script checks the npz's final χ against metrics.jsonl's final rows (all 3 530 seed × run pairs match). Each panel shows the 10-seed mean, every seed as a thin line, and the band the paper's plotting code uses: ±1 s.d. (ddof 1) on χ panels, ±SEM on Fig. 2c activity. — because r4 is the checked full run that holds every sweep (Fig. 2b, ED 8a, 8b) and Fig. 2c, all with 10 seeds. Plan §1.1 and D-C13 fix the band types to match the notebook. Drawing every seed shows the spread across seeds directly, so a single-seed outlier (e.g. LPL at σ_y = 32.4) cannot hide inside the band.
- 15:35 · agent `r0015-toy-figures`: Paper curves are overlaid as hollow gray markers from the digitized JSONs. Pred. off readings below σ_y = 0.75 are dropped, and Oja is not overlaid because it was never digitized. — because EVIDENCE.md §6: below σ_y ≈ 0.75 the gray mask catches legend text, or the line lies under the orange LPL stroke. The readings there (0.14–0.57) are not the curve. Markers rather than lines keep the paper's values from being mistaken for one of our series.
- 15:35 · agent `r0015-toy-figures`: Figure palette: LPL #CC79A7, Pred. off (Hebbian only) #D55E00, Hebb. off (predictive only) #0072B2, Oja #F2A600, with Oja dashed and Hebb. off dotted. Every panel's three-colour set passes the dataviz skill's validate_palette.py (light surface, all pairs). The figures are static light-theme PNG/SVG plus CSV tables, with no interactive layer or dark variant. — because Hebbian-only and predictive-only reuse the deck's HEBBIAN and PREDICTIVE colours (slides/style.py), so a rule keeps its colour on every slide. The violet first tried for LPL failed the normal-vision floor against #0072B2 (ΔE 14.7). Line styles follow the paper and keep coinciding lines visible. The figures are for a Zoom slide deck on a white background, so hover and dark mode do not apply. The CSVs serve as the table view.
- 15:35 · agent `r0015-toy-figures`: The Fig. 2c figure adds a second panel, χ over training (± s.d.), beside the paper's activity panel. The "not judged" shading spans halfway (geometric for σ_y) to the nearest judged grid points: σ_y 0.829–1.207 and P 0.439–0.561. The pass/fail verdicts on T1–T5 and T4b are left to r0017. — because r0011 found that χ stays at 0.73 for the collapsed Hebb. off neuron and asked r0015 to show χ next to activity. The shading covers exactly the grid points plan §2 leaves unjudged (σ_y 0.910 and 1.099; P 0.449–0.551). rlab claims recompute from one card's own runs, and plan §5 item 6 gives the results write-up to r0017. This card therefore gives a qualitative comparison only (figures/README.md).
- 15:36 · rlab `r0015-toy-figures`: Finished step `work`; handed to the independent checker
- 15:36 · researcher `r0010-smoke-run-and-vram-time`: Answered “The laptop timing run (r1, RTX 4060, fp32, batch 1024 pairs, full VGG-11 LPL) took 9.4 s per epoch, with 2.2 GiB peak GPU memory and 27 s per monitoring pass. That works out to about 2.3 h per run at the paper's 800 epochs, or about 42 h for all 18 runs one after another. The plan says to fix the epoch count E from timing on the HPC 4g.40gb slice, but the HPC isn't an rlab target yet. Setting it up means writing ~/.config/rlab/targets.toml, installing uv in your HPC home directory, copying the code and CIFAR-10 there, and submitting one ~15-minute timing job. How should I fix E?”: Set up the HPC and time there (Recommended)
- 15:38 · rlab `r0015-toy-figures`: The checker passed it (verdict 001): passed with 1 findings

## 2026-12-05

- 18:10 · agent (Claude Code, researcher's request "use HF credits if you need to train"): the conv-net runs move from the planned HPC slices to Hugging Face Jobs. Code goes to the private dataset `HatemSaadallah/lpl-reproduction-runs` (`code/`, with `GIT_REVISION` and `GIT_DIFF.patch`) through `research/experiments/convnet/push_code_hf.sh`; each job (`launch_hf.sh` → `hf_job.sh`) installs `uv.lock` with `uv sync --frozen`, downloads CIFAR-10 (torchvision checks the MD5), runs the unchanged `convnet/run.sh` for one condition and seed, and uploads the run folder to `runs/<name>/`. — because the HPC target was never set up, and HF Jobs gives the same locked environment on a data-centre GPU.
- 18:10 · agent: timing (config `timing` cut, LPL, seed 0, 3 epochs): H200 3.0–3.3 s/epoch with 22 loader workers (`runs/timing-h200`), A100 9.2–10.2 s/epoch with 11 workers (`runs/timing-a100`, CPU-bound), RTX PRO 6000 failed (`no kernel image`: the locked torch 2.14.1+cu126 has no Blackwell sm_120 kernels; `runs/timing-rtxpro`). **E = 800 epochs, the paper's value**, on `h200` with `LPL_NUM_WORKERS=22`: about 45 min and ≈ $4 per (condition, seed). This removes deviation D-C2. — because 18 runs × ≈ $4 is well inside the budget the researcher allowed, and E = 800 makes C1q a like-for-like comparison.
- 18:10 · agent: data-loader workers 6 → 22 on the cloud runs (new `--num-workers` / `LPL_NUM_WORKERS` override, recorded in each run's `config.resolved.json`). — because the worker count only decides which worker draws a sample's augmentations, not their distribution; the config's 6 was sized for the HPC's CPU cap. New deviation D-E6.
- 18:10 · agent: `run_manifest` keys are POSIX paths (`as_posix`), so the manifest and its test are the same on Windows and Linux. No effect on any run.
- 18:25 · agent: first production launch (20 jobs, 18:07) failed at data download: `e800-pred_off-s2` stopped with `URLError: [Errno 110] Connection timed out` on the Toronto CIFAR-10 URL, and the other 19 had downloaded nothing after ~7 min, so they were cancelled before any training step. The archive (MD5 c58f30108f718f92721af3b95e74349a, torchvision's expected value) is now in the runs repo at `data/cifar-10-python.tar.gz`; `hf_job.sh` places it before torchvision's checked extraction. All 20 jobs were relaunched under the same run names, so the failed attempt's folder was overwritten; no training happened in it, so no result is lost. — because parallel jobs overloaded the slow origin server.
- 20:30 · agent: the one-time test evaluation (`lpl/convnet_test.py`, new) runs on this laptop's CPU (Windows, torch 2.15.0+cpu; `runs/test-eval/env.json`) from the downloaded final checkpoints, with the local CIFAR-10 archive (same MD5). No HF credits needed. A first attempt failed before loading any data (relative data root, wrong working directory). A second attempt stalled on the Hebb. off checkpoint (subnormal floats from the collapsed network; ~5 min with no progress) and was killed after scoring 6 checkpoints; its partial record is kept in `runs/test-eval-aborted/`. The evaluation now calls `torch.set_flush_denormal(True)` and was rerun from the start, so every reported test number comes from the single complete record `runs/test-eval/metrics.jsonl`. Nothing was selected on test scores; rescoring the same checkpoints is deterministic. — because a probe on a ~0.003-activity network spends its time in subnormal arithmetic on CPU.

### 2026-12-05 (evening): results, deck, Q&A (r0016, r0017, r0020, r0021)
- Results written in `research/experiments/results.md`. 13 of 15 pre-registered criteria hold.
  C3 fails (block-1 Hebb. off activity is 6.4 % of LPL's against a 1 % cutoff) and C5 fails
  (Pred. off's block-8 PR 23.9 < LPL's 34.3). Both are reported as failed; the cutoffs were
  not moved.
- Readout figure: the pixel and chance labels moved into the legend, where they no longer
  overlap the data. `draw_collapse` was split into one function per panel; its output is
  pixel-identical.
- Deck generated by `presentation/build_deck.js` (pptxgenjs). Three wide figures got their own
  slides, so the deck has 21 main slides instead of the outline's 18; the mapping is in
  `outline.md`. The PDF was exported with LibreOffice and every slide was checked by eye.
- Q&A answers are in `presentation/qa-prep.md`. Not done: recomputing PR at several batch
  sizes, which would test one possible cause of the C5 mismatch.

## 2026-12-06

- researcher: "we need 4 seeds not 3 and all the untested things need to match the paper
  exactly". Seed 3 was trained for the six trained conditions on the Bocconi HPC (Slurm `stud`,
  MIG 4g.40gb slices of an A100 80GB, code `fcaafb5`, `slurm_job.sh`, ~12 s/epoch, 800 epochs,
  all exit 0, finished 2026-12-06 05:30). Seeds 0-2 stay as they are (H200, HF Jobs).
- agent, decided before any new test-set number was seen:
  - D-S4 resolved: n = 4 seeds, as the paper. Tables report mean ± s.e.m. (n = 4) like Table 1,
    with s.d. and min-max next to it.
  - D-C9 aligned with the code that drew ED Fig. 9c-d: activity, dead units and participation
    ratio (per test batch of 256, as `eval.py`) are now measured on the **test** images for all
    four seeds (`convnet_test --measure representation`, record `runs/test-representation/`).
    The validation-split values stay in the run folders and are reported alongside. This is a
    measurement of fixed networks; nothing is chosen from it.
  - Seed 3's readout is scored on the test set in its own record (`runs/test-eval-s3/`) with the
    same protocol as seeds 0-2 (probe fitted on the 10k validation split, scored on test). Seeds
    0-2 are not rescored.
  - Random-init and pixel baselines for seed 3 run on the laptop CPU (`baseline-*-s3`), as
    their seeds 0-2 needed no GPU either.
  - Not changed, because the paper's published numbers come from the official code and we
    already follow it (plan §4.3): symmetric predictive loss, decorrelation per erratum, ε,
    LR schedule, decay sign, grayscale augmentation. The 40k/10k split already reproduces
    pl_bolts' `random_split` with seed 42. Remaining differences that cannot be removed:
    hardware and library versions (D-E1, D-E5-E7), cv2 vs torchvision blur (D-E3), and the
    scope choices D-S1-S3, S6.
- researcher: "go ahead and do the swap experiment" (after being told the STL-10 version needs
  about five days of HPC time and the CIFAR version a few hours plus pretraining). The
  researcher also asked for the student ID and the HPC's internal address to be replaced by
  placeholders in the current files (not in git history); done in `28a7820` and in the HF
  dataset's seed-3 logs.
- agent: the swap experiment is run on CIFAR-10 (D-W1), with bias-free pretraining (4 seeds,
  800 epochs, Adam state saved) on the Bocconi HPC. Protocol, cutoffs W1–W5 and deviations
  D-W1–W3 written into the plan (§1.4, §2.3, §4.1) before any swap code ran. The cutoffs are the
  agent's; the researcher has not reviewed them.
- Pre-registered swap run (`swap-exposure-s02`, `swap-exposure-s13`, code `6461f8a`, all exit 0):
  W1 and W4 **falsified**, W2 and W3 supported only trivially (selectivity rose everywhere:
  swap 1.10 ± 0.07, non-swap 1.27 ± 0.03, control 1.11 ± 0.04, mean ± s.e.m., n = 4). W5: the
  dense outputs are barely position-invariant (cosine X1/Xc 0.11, X2/Xc 0.30), and the
  stage-2 loss was still falling at epoch 10 in every seed.
- researcher: "diagnose this i think we did something wrong or different", then "keep checking
  and training until u match the paper results fully".
- agent, post hoc (after seeing the results): diagnostics are run one change at a time, each in
  its own config and run folder, reported next to the pre-registered run and never in place of
  it; W1–W4 stay judged on the pre-registered run. Diagnostic 1, `diagnose-dense100.yaml`:
  identical to `config.yaml` except 100 dense epochs and W5 logged every 5 epochs (was the dense
  layer undertrained?). Known structural difference: the paper's 96-px images give a 3 × 3 map
  per image that its 13 × 1 pooling averages into one cell; our 32-px images give one cell
  with no averaging (D-W1).
- agent, post hoc: positive control (`swap_control.py`, `run.sh control`, CPU, seed 0, conv
  frozen; `controls/positive-control-seed0/controls.json`). A dense layer made position-invariant
  by tying its 13 row blocks (cosine 0.93 / 0.97) still does not lower absolute selectivity:
  after 400 exposures swap 1.98, non-swap 1.87, control 1.78 with LPL, and 2.27 / 1.94 / 1.86
  with the predictive term off. The predictive term's effect is specific to the swap position
  (−0.29 there against −0.07 and −0.08), so the pipeline carries the mechanism; the absolute
  drop is masked by growth of every response difference. The stage-2 dense layer of the real run
  repeats that run (1.18 / 1.26 / 1.15), so freezing the conv blocks does not change the result.
  One seed only.
- agent: checked and rejected an efficiency shortcut from code review (run the conv blocks on the
  32 × 32 image and place its map in the slot). It is not equivalent: on the canvas, the image's
  own map cell differs by 83 % (relative norm) from a 32 × 32 pass and the other 12 cells carry
  more activity (×1.09) than it, because each 3 × 3 convolution spreads activity into the empty
  rows (seed 0, 16 validation images).
- Diagnostic 1 (`swap-dense100-s01`, `swap-dense100-s23`, code snapshot `code-diag1`), seeds 0
  and 2 finished: W5 cosine X1 / X2 after 100 dense epochs 0.74 / 0.77 (seed 0) and
  0.71 / 0.69 (seed 2), still rising at epoch 100. Selectivity after 400 exposures, LPL: swap
  0.96 / 0.98, non-swap 1.12 / 1.14, control 1.05 / 1.08; P fell and N rose at the swap
  position in both. Predictive term off: swap 1.17 / 1.21, non-swap 1.18 / 1.22.
- Diagnostic 1 complete (both jobs exit 0; `figures/diagnose-dense100/`, n = 4, mean ± s.d.):
  W5 cosine X1 / X2 0.68 ± 0.05 / 0.72 ± 0.04. Selectivity after 400 exposures, LPL: swap
  0.90 ± 0.08 (per seed 0.96, 0.83, 0.98, 0.83), non-swap 1.10 ± 0.06, control 1.03 ± 0.04;
  predictive term off: swap 1.15 ± 0.05, non-swap 1.20 ± 0.06, control 1.11 ± 0.04. At the
  swap position P fell and N rose in all four seeds (the direction of W4). The swap curve is
  below the non-swap curve in every seed, but no seed reaches the W1 cutoff of 0.8. Post hoc:
  W1–W4 stay judged on the pre-registered run.
- agent, post hoc: diagnostic 2, `diagnose-dense400.yaml`, identical to `diagnose-dense100.yaml`
  except 400 dense epochs (W5 every 20). Question: does the swap effect keep growing as the
  dense layer becomes more position-invariant? About 65 min per seed on a 4g.40gb slice.
  Code snapshot from the working tree after the /simplify refactor, which reproduces the earlier
  verdicts and aggregates exactly and the positive control to 4e-7.
- researcher, on the spiking network: "bro do it and do everything please, why are you making
  calls yourself?". agent: the earlier reason for leaving it out ("much more compute") was
  wrong and is withdrawn: 125 neurons, and the authors released their Auryn code
  (`spiking_simulations/`, official repo `0210f55`). Experiment `spiking` added: protocol in
  plan §1.5, criteria K1–K7 in §2.4, deviations D-K1–D-K4 in §4.5, all written before Auryn was
  built or any simulation ran. The cutoffs are the agent's; the researcher has not reviewed
  them. The authors' code is run unchanged; four seeds (123, the paper's, and 124–126).
- 2026-12-06 19:30 · researcher: on the swap result, "it doesn't make sense to have it falsified
  […] the results should be close because it's a bit probabilistic but shouldn't be too far".
  Asked which STL-10 run to do, after the agent corrected its cost estimate (about 56 GPU-hours
  per seed on a 4g.40gb slice, not "hours"), the researcher chose "Full paper setup on HPC":
  STL-10 at 96×96, 800 pretraining epochs, 4 seeds. agent: this is a second, post-hoc swap run
  on the paper's own dataset; the pre-registered CIFAR-10 verdicts (W1, W4 falsified) stay as
  recorded. Its protocol, criteria and deviations go into the plan before any STL-10 run starts.
- 2026-12-06 19:30 · agent: diagnostic 2 (400 dense epochs), seeds 0 and 2 of 4, read from
  `swap-dense400-s01` and `-s23` metrics on the HPC: LPL swap selectivity 0.925 and 0.880
  (100 epochs: 0.964, 0.981), non-swap 1.079 and 1.070, control 1.017 and 1.042; invariance
  cosine 0.85/0.90 and 0.83/0.85. Pred. off: swap 1.148 and 1.114. No seed reaches 0.8.
  Seeds 1 and 3 still running.
- 2026-12-06 20:15 · agent: found the authors' notebook for Fig. 4 while preparing STL-10. Our
  stages 2–3 follow the Methods text and differ from it (dense layer: SGD 0.02 at 1024 pairs,
  about 930 steps, no bias, against Adam 1e-3 at 128, about 7 400 steps, with bias; views,
  loss grouping and P/N convention also differ). Added `protocol: notebook` next to the
  unchanged `methods` protocol, plan §4.6 written before any run of it. Order: CIFAR-10 with
  the notebook protocol first (minutes per seed), then STL-10. Spiking: deviations D-K5 (seed
  for the connectivity script) and D-K6 (two MPI calls in Auryn, direct compile) recorded
  before any simulation.
- 2026-12-06 20:40 · agent: diagnostic 2 complete (400 dense epochs, 4 seeds, post hoc; HPC
  runs `swap-dense400-s01`, `-s23`, read from their metrics files, not yet pulled). LPL swap
  selectivity at exposure 400 per seed: 0.925, 0.685, 0.880, 0.827 (mean 0.829); non-swap
  1.079, 0.912, 1.070, 0.989; control 1.017, 0.956, 1.042, 1.024. P fell and N rose at the swap
  position in 4 of 4 seeds. Pred. off swap: 1.148, 0.972, 1.114, 1.098. Invariance cosine
  0.83–0.90. One seed is under the 0.8 cutoff, three are not, so W1 is still not met.
- 2026-12-06 20:40 · agent: the HPC's OpenMPI 5 module cannot run programs (libhcoll and other
  libraries missing on login and compute nodes), so the spiking smoke job failed at start.
  Rebuilding Boost.MPI, Auryn and the simulator against the Intel MPI module, which runs.
  The co-author's HPC account is at its disk quota and cannot hold STL-10 (3.1 GB); STL-10
  runs stay on the first account until space is freed there.
- 2026-12-06 20:55 · agent: notebook protocol on CIFAR-10 (plan §4.6 run 1, post hoc), run
  `swap-notebook-s0123`, figures and CSVs in `swap/figures/notebook-protocol/`: W1–W4 all
  supported. LPL swap selectivity per seed 0.660, 0.682, 0.700, 0.647 (mean 0.672, s.d. 0.024);
  non-swap 1.042 ± 0.040; control 1.043 ± 0.020; P fell and N rose in 4 of 4 seeds. Pred. off:
  swap 0.962 ± 0.021. Per §4.6 the earlier miss is attributed to this project's reading of the
  Methods for stages 2–3, not to the dataset. The pre-registered verdicts (W1, W4 falsified
  under the `methods` protocol) stay as recorded. Diagnostic 2 figures in
  `swap/figures/diagnose-dense400/`. STL-10 smoke (`swap-stl10-smoke`, 2 epochs of the smoke
  cut): GPU peak 17.8 GiB at 1024 pairs.
- 2026-12-06 20:57 · researcher: freed scratch space on the HPC cluster so the STL-10 data
  and runs fit within the disk quota.
- 2026-12-06 21:10 · agent: correction to the 20:15 entry. "About 930 steps" and "about 7 400
  steps" are the STL-10 counts (95 000 images). On CIFAR-10 (40 000 images) the methods
  protocol's dense stage took 400 steps at 1024 pairs (run metrics), and the notebook protocol
  about 3 100 at 128. The swap write-up (results §3.4–3.6, README, deck, notebook 3) uses the
  CIFAR-10 counts.
- 2026-12-06 21:25 · agent: checked the two conv-net failures against the authors' code and
  the saved outputs of their notebook `3 - Deep nets.ipynb` (post hoc, nothing run). Measurement
  and ablation code match ours. C3: block-1 Hebb. off activity is about 7 % of LPL's in the
  published ED 9d and in their notebook, like our 6.2 %; the cutoff "< 1 % at every block" was
  stricter than the figure. C5: their notebook's saved CIFAR-10 output shows LPL ≈ 34 and
  Pred. off ≈ 23 (by eye), our values and ordering; the published ED 9c shows the reverse.
  Both verdicts stay failed as pre-registered; results §2.5 records the comparison.
- 2026-12-06 21:22 · researcher: "run STL-10", after being told CIFAR-10 already meets W1–W4
  under the notebook protocol and that the agent recommended skipping. Launched plan §4.6 run 2:
  `swap-stl10-pretrain-s0` and `-s1` on the first HPC account (24-h jobs, chained, resuming from
  checkpoints), seed 2 on the co-author's account after the dataset upload; seed 3 follows when
  a slot is free. The accounts allow 4 submitted and 2 running jobs each, so later links of each
  chain are submitted as earlier ones end.
- 2026-12-06 21:45 · agent: spiking simulator rebuilt against the cluster's Intel MPI module
  (2021.8) in a second folder; it starts and runs on the login node. Changes: Boost is told
  the wrapper's path (`using mpi : <mpicxx> ;`), `slurm_job.sh` loads Intel MPI by default.
  The build script's own link step left no binary on that attempt; the same link command run
  by hand produced it. The script has therefore not been shown to finish unattended with
  Intel MPI. STL-10 pretraining measured at 68 s per epoch (about 15 h for 800), not the 56 h
  estimated; all four seeds were started (two per account), one 24-h job each.
- 2026-12-06 21:50 · agent: spiking smoke run passed end to end on the first account's login
  node (lpl, seed 123, 30 simulated seconds after the simulator's own 1 800 s of priming;
  about 9 CPU-minutes), so a full run of 100 000 s is estimated at 8–9 h. The priming phase is
  the authors' (`primetime = 3 * tau_mean`) and was not in the plan's description. All 20 runs
  queued as four CPU jobs (lpl, pred_off, hebb_off on the first account; inhib_off, inhib_fixed
  on the co-author's, with a copy of the built simulator); they start when the STL-10 jobs
  free the two running-job slots per account.
- 2026-12-07 14:05 · agent: incident. STL-10 seeds 1 and 3 finished (about 16 h each). When
  the first spiking job then started on a compute node, Intel MPI chose the InfiniBand
  transport, could not lock memory and printed UCX errors without end: about 2 GB of log per
  run in 25 minutes. The first account reached its disk quota and STL-10 seed 0 failed at epoch
  749 of 800. The simulator had only been smoke-tested on the login node. Actions: both spiking
  jobs cancelled and their folders deleted on both accounts; seed 0 resubmitted and resumed
  from its checkpoint at epoch 749 (same seed and state, so the run is one continuous training);
  `slurm_job.sh` now sets `I_MPI_FABRICS=shm` and caps each run's log at 20 MB; a two-run smoke
  job is on a compute node before any full run is queued again.
- 2026-12-07 16:30 · agent: STL-10 run (plan §4.6 run 2, post hoc) complete: four networks
  pretrained for 800 epochs (`swap-stl10-pretrain-s0..s3`; seed 0 in two jobs, resumed at
  epoch 749), swap stages in `swap-stl10-exposure-s01` and `-s23`, figures and CSVs in
  `swap/figures/stl10-notebook-protocol/`. W1–W4 all supported. LPL swap selectivity per seed
  0.606, 0.525, 0.498, 0.569 (mean 0.550, s.d. 0.048); non-swap 1.021 ± 0.055; control
  1.038 ± 0.009; P fell and N rose in 4 of 4 seeds. Pred. off: swap 0.928 ± 0.041. Invariance
  cosine 0.903 at both positions. The drop is larger than on CIFAR-10 under the same protocol
  (0.672 ± 0.024) and still smaller than the paper's figure (about 0.3, read by eye).
- 2026-12-07 16:40 · agent: my ID scrub of the pulled STL-10 records replaced seven digits
  inside one loss value of `swap-stl10-pretrain-s1/metrics.jsonl` (a coincidental match in a
  float), which broke that line. The file was restored from the HPC copy, which contains no
  path, host or ID; the digit sequence in that one number is a coincidence, not an ID. Scrubs
  now apply to log and text files only, never to metrics.

## 2026-12-08

> **Note:** the entries for 8–10 December were backfilled on 11 December 2026 from run records
> and timestamps. Commits made after `37e57a7` were folded into one commit by the 11 December
> history rewrite (`research/commit-map.md`), so work after `37e57a7` is cited by run record,
> not commit ID.

- researchers: scope expanded beyond the first plan to the STDP protocols (Fig. 6, ED Fig. 7)
  and the CIFAR-10 end-to-end LPL, end-to-end supervised and layer-local contrastive conditions
  (Table 1). Protocols, criteria (S1–S3, E1–E3) and deviations written into the plan and
  committed before any of these runs started (`32b05b0`).

## 2026-12-09

- researchers: scope expanded again to MNIST toy digits (Supp. S4, criteria M1–M2) and 3D Shapes
  (ED Figs 4–5, criteria D1–D3), committed before any run (`ed2d119`); then STL-10 layer-local
  (Fig. 3) at 400 epochs instead of the paper's 800 (D-L2, budget), Extension #1 (post-hoc STDP
  metaplasticity phase diagram, no verdict, D-P6) and Extension #2 (layer-local VICReg at its
  default coefficients, the only §1.11 condition queued; ResNet and AlexNet deferred), committed
  in `37e57a7`. ImageNet-1k stays out (HPC disk and quota limits).
- researchers, decision D-L7 (STL-10 plan / code mismatch): the STL-10 runs were launched on the
  protocol the code implements, not the plan's bullets: batch 256 pairs (paper 1 024), all
  100 000 unlabeled images, the probe and `supervised_ll` on 4 000 labelled images (paper
  4 500) with 1 000 for monitoring, evaluation every 20 epochs. Test data untouched either way.
  Reported as a modified protocol; the STL-10 result is labelled exploratory.
- STDP run (`c438e63`): S2 and S3 supported, S1 (causal window) falsified at the planned
  initial mean of 20; the three seeds are identical, so it counts as one run. Spiking network
  20 of 20 runs, K1–K7 met in 4 of 4 seeds; CIFAR-10 end-to-end runs and test evaluation
  (`77cc940`); 3D Shapes 16 of 16 runs and contrastive test evaluation.

## 2026-12-10

- Extension #2 results: layer-local VICReg, 3 seeds. The initial harness fitted the probe on
  the 40,000 training images (55.56% at L8), which differed from §2's 10,000-image validation
  probe; corrected on 11 December by re-scoring with the 10,000-image validation probe
  (54.54%).

## 2026-12-11

- STL-10 Fig. 3: 21 of 21 runs at 400 epochs, L1–L4 supported in every seed.
- Extension #2 re-scored on the authoritative 10k-validation probe, so VICReg and LPL are
  compared on the same probe split and seeds: block 8 VICReg 54.54 ± 0.19 % against LPL
  60.18 ± 0.27 % on seeds 0–2 (gap 5.65 ± 0.46 pp; 5.13 pp against all four LPL seeds)
  (`summary_tables/vicreg_val10k_vs_lpl.csv`). Wording fixed as "VICReg at default
  coefficients (25, 25, 1) scores lower under layer-local training", one untuned setting.
- 3D Shapes: hue-only D3 Spearman ρ computed post hoc, on validation and
  on the held-out test split (`shapes3d/figures/shapes3d_summary.csv`): LPL 0.973 / 0.974,
  Pred. off 0.067 / 0.039, pixels 0.010 / 0.006. The original six-factor D3 stays unjudged.
  Test-split figures added.
- researchers: reviewed and adopted every criterion, cutoff and listed deviation, including
  the cutoffs earlier marked as the agents' and not yet reviewed (swap W1–W5, spiking K1–K7,
  STDP S1–S3, and the later workstreams).
- Repository clean-up: HPC user IDs scrubbed from the 3D Shapes checkpoint paths in all 16 run
  records; the `.rlab/` workflow folder is removed from the repository at HEAD. The history
  after `37e57a7` was rewritten to drop those paths from every earlier commit
  (`research/commit-map.md`).

## 2026-12-17

- Deck revised after a slide-by-slide visual review (numbers unchanged; every figure redrawn
  from the recorded files, and no CSV or metrics file changed). The script now runs 19:00
  rather than 20:00, leaving a minute of the 20-minute slot for Zoom: the four-pillars agenda
  slide is cut and slide 10 trimmed from 1:15 to 0:50; `build_deck.js` checks for 19:00.
- Colour policy: the predictive / Hebbian / decorrelation colours apply to slide 7 only and are
  no longer promised for the whole talk. LPL is pink in every plot of ours (the VICReg figure
  changed from blue to pink, VICReg itself to brown); slide 10 says once that the paper draws
  LPL orange.
- Notation and wording: the Oja/BCM schematic writes the neuron's output as z, as the LPL
  schematic does; the paper's 81.7 % is called "supervised layer-local training" so it is not
  confused with the 87.1 % end-to-end ceiling on slide 15.
- Figure fixes: Eq. 1 about twice as large; σ_y, Δw / w_init and t_post − t_pre drawn as maths;
  the overlapping Δt end labels removed from the frequency panel; cut-off axis labels in the
  spiking summary fixed; the phase-map legend uses plain names (the CSV keeps its enum
  values); the closing slide is a three-column summary with "Thanks, questions?".
- The PDF was exported with LibreOffice using Carlito and Caladea, the metric-compatible
  open versions of Calibri and Cambria, because this machine lacks the originals.
- Talk restructured after a second brief: 16 main slides in 18:30 (was 20 in 19:00), leaving
  1:30 for Zoom, the handover and pauses. Researchers' decisions: Hatem presents slides 1–8,
  Nour 9–16; total 18:30. The background is merged into slides 2–6, the paper's results into
  one slide (its figures move to backups B6–B8), a methods slide is added, and our results get
  8:25 instead of 7:20. Math boxes show the colour-coded LPL objective and the BCM threshold
  Θ(t) = z̄ + (σ_z²/λ) dz/dt; the derivation is backup B4.
- Speaker notes are now structured (speaker, time, SAY, → NEXT, MATH BOX, GRAPH, OPTIONAL) and
  the build writes them to `presentation/script.md` as well as the PowerPoint notes, so the
  two cannot drift. The pace check counts only the spoken parts; the build also checks the
  speaker order.
- The STDP extension's main slide shows only the σ² = 0.1 slice of the phase map (new figure
  `stdp_phase_slice`, drawn from the same CSV; no new simulation); the full map is backup B19.
  The threshold explanation stays labelled as a hypothesis, post hoc and unverified.
- No number changed and nothing was re-run. One build guard added: slide 11 says LPL is ahead
  of VICReg in every seed, and the build now checks it against the per-seed CSV.
- Second pass on the 16-slide deck after an examiner-style review, which found the work strong
  and the points lost on theory depth and framing. Researchers' decisions: make the theory and
  framing changes (tiers 1 and 2 of the review), and title results slides with the scientific
  claim, with the caveat one line down. A new slide 8 derives, for one linear neuron, why LPL
  is selective at every noise level (direction: least change per unit of variance; length:
  decay against the Hebbian push) and predicts the LPL activity, 3.43 from the toy config,
  against 3.41 measured (a new build guard checks they agree within 2 %). The methods slide
  moves to backup B25 so that B1–B24 keep their numbers. Slides 5, 6 and 12–16 reworded (BCM-
  like rather than BCM, locality narrowed, swap mechanism, spiking model defined); a
  three-panel spiking figure (`spiking_talk`) is drawn from the same recorded runs. Still
  18:30; Hatem 8:55, Nour 9:35. No number changed and nothing was re-run.
- Review fixes: slide 15 says the three divergent results "diverge in part" rather than calling
  them details, since the swap and the STDP window are headline findings of the paper; the
  supervised curve on slide 10's readout figure is labelled "Supervised (layer-local)" and the
  script says so (figure redrawn from the same runs; its aggregate table is unchanged); σ_y in
  slide text is set with a real subscript.
