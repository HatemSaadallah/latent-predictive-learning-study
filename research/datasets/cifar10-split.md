# CIFAR-10: split, two-view augmentation and overlap audit (card r0006)

Code: `src/neuroscience_project/lpl/data.py` (split, transforms, datasets),
`lpl/split_audit.py` (audit), `lpl/audit_figure.py`, `lpl/view_samples.py`; tests in
`tests/test_lpl_data.py`. All evidence is produced by `scripts/verify_data.sh` into
`research/evidence/r0006-cifar-10-split-and-augmentation/`. The last run was on 2026-11-28 and
all 12 checks exited 0 (`summary.txt`). The script hashes the sources it checks
(`sources.sha256`) before running.

## 1. Source

| Item | Value |
|---|---|
| Dataset | CIFAR-10, python version (Krizhevsky, 2009, *Learning Multiple Layers of Features from Tiny Images*) |
| URL | https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz (page: https://www.cs.toronto.edu/~kriz/cifar.html) |
| Downloaded by | `uv run python -m neuroscience_project.lpl.data` → `torchvision.datasets.CIFAR10(download=True)`, the same loader pl_bolts used for the paper |
| Archive MD5 | `c58f30108f718f92721af3b95e74349a`, which matches torchvision's built-in value (`archive-md5.log`). torchvision also checks each batch file's MD5 on every load |
| Location | `data/cifar10/` (gitignored, 163 MB archive + 178 MB extracted); audit hash lists in `data/cifar10-audit/` |
| Licence | None stated. The dataset page asks users to cite the 2009 tech report. The images are small web photos of objects and animals (80 Million Tiny Images subset), with no personal records |

## 2. Split

**Sizes: 40 000 pretrain / 10 000 val from the official 50 000 training images; the official
10 000-image test set is kept whole for the end.** The card text asked for 45k/5k. On
2026-11-28 (card r0004, ask_user) the researcher chose the paper's 40k/10k instead, and that
answer overrides the card (decision log, reproduction plan §0 and §1.2).

| Split | What it is | Size | Used for |
|---|---|---|---|
| `pretrain` | `randperm(50 000, seed 42)[:40 000]` | 40 000 | layer-local LPL pretraining (two views per image) |
| `val` | `randperm(50 000, seed 42)[40 000:]` | 10 000 | final linear probe fit; activity, PR, dead units |
| `val_fit` | `val[randperm(10 000, seed 42)[:8 000]]` | 8 000 | monitoring probe fit during training |
| `val_eval` | `val[randperm(10 000, seed 42)[8 000:]]` | 2 000 | monitoring probe score during training |
| `test` | official `test_batch` | 10 000 | **the one final evaluation only** |

- **Same split as the paper's code.** pl_bolts 0.5.0 (`vision_datamodule.py:83-101`,
  `val_split=0.2`, `seed=42`) calls
  `random_split(dataset, [40000, 10000], generator=torch.Generator().manual_seed(42))`, which
  is `randperm(50 000)` followed by slicing. `build_split()` makes the same call, and
  `test_split_matches_pl_bolts_random_split` checks it against `random_split` itself under the
  installed torch 2.14.1.
- **Frozen.** The sha256 of each split's int64 index array is a constant in `data.py`
  (`FROZEN_SPLIT_SHA256`). `load_split()` rebuilds the split and raises `SplitMismatchError`
  if any hash differs, so a change in torch's random stream cannot quietly move images between
  splits. All dataset constructors go through `load_split()`.

  | Split | sha256 of indices |
  |---|---|
  | pretrain | `42d267ac1bab4a2cb6b1657f1c85503a0a1850d7504ae9531105d991e5cae7d9` |
  | val | `3c9200f47d6266c8dac9045e41b44f26bbd7138b7009bf8d90a0b5757e5533bd` |
  | val_fit | `37b59de6ad23efcee25f7bde209a4a482731f903ed6a1569731a1e6732d80586` |
  | val_eval | `c59a0f720d9d082dee122ac984695a89c4f17e0850d5c067a84c6a91dd4711b0` |

- **Seeds.** The split seeds are fixed constants (42, as in pl_bolts; the 8k/2k sub-split
  value is arbitrary) and do not change with the run seed. For runs, `loader_generator(seed)`
  is the DataLoader generator and `seed_data_loader_worker` the `worker_init_fn`. Every random
  augmentation draw comes from torch's RNG, so the run seed fixes shuffling and every view
  (`test_views_repeat_under_the_same_torch_seed`).
- **Nothing is fitted on data.** Normalisation uses pl_bolts' fixed CIFAR-10 constants
  (mean (125.3, 123.0, 113.9)/255, std (63.0, 62.1, 66.7)/255), as the paper's code does.

Class counts (airplane … truck), from `split_audit.json`:

| Split | counts per class |
|---|---|
| pretrain | 4027, 3990, 3994, 4033, 4037, 3976, 3975, 3965, 4002, 4001 |
| val | 973, 1010, 1006, 967, 963, 1024, 1025, 1035, 998, 999 |
| val_fit | 763, 807, 812, 763, 776, 810, 824, 828, 813, 804 |
| val_eval | 210, 203, 194, 204, 187, 214, 201, 207, 185, 195 |
| test | 1000 each |

The split is random, not stratified, as in pl_bolts, so val classes range from 963 to 1035.

## 3. Two-view augmentation (the paper's stand-in for temporal transitions)

The paper makes "consecutive" inputs from two independent random augmentations of one image.
`TwoViewTransform(view_transform())` draws the per-view pipeline twice;
`pretrain_pairs()` returns the 40 000 pretraining images as `((view1, view2), label)`.

| Step | Official code (`simclr_transforms.py`, H = 32) | Here (`data.py`) |
|---|---|---|
| 1 | `RandomResizedCrop(32)` (scale 0.08–1, ratio 3/4–4/3, bilinear) | same |
| 2 | `RandomHorizontalFlip(0.5)` | same |
| 3 | `RandomApply([ColorJitter(0.8, 0.8, 0.8, 0.2)], p=0.8)` | same |
| 4 | `RandomGrayscale(0.2)` | same |
| 5 | Gaussian blur, p 0.5, kernel `int(0.1·32)` = 3, σ ~ U(0.1, 2), **cv2**, `np.random` | `RandomApply([GaussianBlur(3, (0.1, 2.0))], p=0.5)`, **torchvision**, torch RNG |
| 6 | `ToTensor`, `Normalize(cifar10 mean/std)` | same |
| eval | `Resize(int(32 + 3.2) = 35)` (bilinear: the code does not pass `interpolation=3`, despite its docstring) → `CenterCrop(32)` → `ToTensor` → normalise | same (`eval_transform()`) |

Differences from the code:
- **Blur library (plan D-E3).** Both build a normalised exp(−x²/2σ²) 3×3 kernel with
  reflect-101 borders. Only uint8 rounding may differ. Not tested pixel for pixel, because cv2
  is not installed.
- **Blur randomness.** It comes from the torch RNG instead of `np.random`, so one DataLoader
  generator fixes all of it.
- **No third "online" view.** The code also returns a third view for an online probe that
  scored the test set every epoch. The plan replaces it with the val-only monitoring probe
  (D-C10).

Checks: the two views of one image differ (`test_two_views_of_one_image_differ`). Over 2 000
draws the grayscale rate is within 0.03 of 0.2 (`test_grayscale_rate_matches_paper_probability`).
`test_view_transform_follows_the_paper_code_order_and_settings` pins the step order and every
parameter in the table.
The eval transform is deterministic and stays inside the normalised pixel range.
`view_samples.png` shows 8 pretraining images (eval view, then view 1, then view 2), drawn
with torch seed 0.

## 4. Overlap audit (`split_audit.json`, `rlab-split-check.log`)

The audit was run with torch 2.14.1+cu126 on CUDA (recorded in the JSON).

| Check | Result |
|---|---|
| Shared indices: pretrain∩val, pretrain∩val_fit, pretrain∩val_eval, val_fit∩val_eval | **0, 0, 0, 0** |
| pretrain ∪ val covers the 50 000 training indices | **50 000** |
| Identical images (sha256 of raw uint8 pixels) shared between splits: the 4 pairs above, plus pretrain∩test and val∩test | **0** for all 6 (also `rlab data split-check` on pretrain/val/test: 0 shared rows for all 3 pairs, exit 0) |
| Identical images within a split | none: distinct images = split size for all 5 splits |

`rlab data hash` of the per-split image-hash lists gives 40 000, 10 000 and 10 000 distinct
rows (`rlab-hash.log`).

**Near-duplicate candidates** (`lpl/near_duplicates.py`):
- **Method.** For each query image, the most correlated reference image by the Pearson
  correlation of raw pixels. This ignores brightness and contrast changes. The query is also
  tried mirrored, and an image is never matched with itself. Shifted, cropped or re-rendered
  copies are not found.
- **The counts are unreviewed candidates.** They are neither a census nor a lower bound, and
  the thresholds are descriptive.

| Query → reference | corr ≥ 0.95 | ≥ 0.98 | ≥ 0.99 |
|---|---|---|---|
| val → pretrain | 83 | 13 | 6 |
| test → pretrain | 79 | 15 | 10 |
| **test → val** (probe fit on val, scored on test) | **20** | 0 | 0 |
| val_eval → val_fit (monitoring probe) | 1 | 0 | 0 |
| pretrain → pretrain | 317 | 60 | 28 |
| val → val | 18 | 2 | 2 |
| test → test | 20 | 6 | 4 |

Visual review:
- **`test_val_candidates.png`** shows all 24 kept test→val pairs (corr ≥ 0.946; each row
  holds 8 pairs as test | val, with the test image mirrored when it matched mirrored). By eye,
  at 32×32, most look like the same photo, shifted or recoloured. A few, small objects on
  plain sky, look like different photos. This review was not tallied formally.
- **`closest_pairs.png`** shows the 8 closest pairs of each comparison, in the table's row
  order. Apart from val_eval → val_fit, those rows also look mostly like copies.

Barz & Denzler (2020, *Do We Train on Test Data? Purging CIFAR of Near-Duplicates*, J. Imaging
6:41, https://www.mdpi.com/2313-433X/6/6/41) estimate that 3.3% of CIFAR-10 test images (~330)
have a near-duplicate in the training set. Our pixel search flags 79 + 20 test images at
corr ≥ 0.95, about 1%, so it most likely misses many.

Consequences:
- No image is in two splits, by index or by exact content.
- Near-copies of test images in val can raise the final probe's test accuracy, since the
  probe is fit on val and scored on test. The paper's numbers carry the same effect, because
  it used the same official test set.
- All conditions share the same splits, but that does not mean they are affected equally.
  Each representation (LPL, the ablations, the random-init net, pixels, the supervised
  baseline) may benefit from near-copies by a different amount. The near-duplicates may
  therefore change both absolute accuracies and the differences between conditions, by an
  unknown amount: this audit measures image similarity only, and no model run has measured
  the effect.
- Near-copies of test or val images in pretrain may also affect results, through what the
  encoder learns from them; the size of that effect is also unknown.
- The official test set is kept unchanged, as the card and plan require. A duplicate-free
  re-test (ciFAIR-10) would need the researcher's approval as a different evaluation set and
  is not planned.

## 5. What was not verified

- **That the indices equal the paper's.** The split equals pl_bolts' call under torch 2.14.1.
  Whether torch 1.11's CPU `randperm` gave the same permutation was not tested (torch 1.11 is
  not installed), so plan deviation D-E2 stands: the sizes match the paper, the indices
  probably do.
- **Pixel parity of blur with cv2** (cv2 not installed).
- **A perceptual or feature-based near-duplicate search.** Only the pixel-correlation
  search (with mirroring) was run, and its candidates were reviewed by eye, not counted.
- **The split for torch 1.11.** An independent audit (data-auditor subagent) re-implemented
  the permutation as a NumPy MT19937 (seed 42) Fisher-Yates shuffle and got the same indices
  as `torch.randperm` here. It believes, without having run torch 1.11, that this is the
  algorithm torch 1.11 used.

## 6. Reproduce

```
./scripts/verify_data.sh   # ruff, pyright, download if missing, audit, pytest, md5, rlab split-check/hash, figures
```

Note: `view_samples.png`, `closest_pairs.png` and `test_val_candidates.png` contain CIFAR-10
images. Whether to publish them with the repository is for the researcher to decide.
