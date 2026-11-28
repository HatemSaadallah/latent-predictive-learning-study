---
claims:
  # Collapse measure (T3): mean |z| over the last 1 000 steps, one row per seed.
  - metric: final/fig2c/lpl/00/window_activity
    agg: mean
    value: 3.430
    tol: 0.001
    run: r4
  - metric: final/fig2c/lpl/00/window_activity
    agg: min
    value: 3.428
    tol: 0.001
    run: r4
  - metric: final/fig2c/lpl/00/window_activity
    agg: max
    value: 3.432
    tol: 0.001
    run: r4
  - metric: final/fig2c/pred_off/00/window_activity
    agg: mean
    value: 3.201
    tol: 0.001
    run: r4
  - metric: final/fig2c/pred_off/00/window_activity
    agg: min
    value: 2.920
    tol: 0.001
    run: r4
  - metric: final/fig2c/hebb_off/00/window_activity
    agg: mean
    value: 4.18e-8
    tol: 1.0e-9
    run: r4
  - metric: final/fig2c/hebb_off/00/window_activity
    agg: max
    value: 7.17e-8
    tol: 1.0e-9
    run: r4
  # Selectivity to the slow feature x, χ (Eq. 9), on 10 000 validation points per seed.
  - metric: final/fig2c/lpl/00/selectivity
    agg: mean
    value: 0.731
    tol: 0.001
    run: r4
  - metric: final/fig2c/lpl/00/selectivity
    agg: min
    value: 0.719
    tol: 0.001
    run: r4
  - metric: final/fig2c/pred_off/00/selectivity
    agg: mean
    value: 0.318
    tol: 0.001
    run: r4
  - metric: final/fig2c/pred_off/00/selectivity
    agg: min
    value: 0.111
    tol: 0.001
    run: r4
  - metric: final/fig2c/pred_off/00/selectivity
    agg: max
    value: 0.681
    tol: 0.001
    run: r4
  - metric: final/fig2c/hebb_off/00/selectivity
    agg: mean
    value: 0.731
    tol: 0.001
    run: r4
  # Output variance var_b z(t) at the last step.
  - metric: final/fig2c/lpl/00/output_variance
    agg: mean
    value: 11.836
    tol: 0.001
    run: r4
  - metric: final/fig2c/lpl/00/output_variance
    agg: max
    value: 12.142
    tol: 0.001
    run: r4
  - metric: final/fig2c/pred_off/00/output_variance
    agg: mean
    value: 13.607
    tol: 0.001
    run: r4
  - metric: final/fig2c/pred_off/00/output_variance
    agg: min
    value: 12.206
    tol: 0.001
    run: r4
  - metric: final/fig2c/hebb_off/00/output_variance
    agg: max
    value: 7.31e-16
    tol: 1.0e-17
    run: r4
---
# Toy runs: LPL, Hebbian-only, predictive-only

## What was run

| Run | Kind | Code | Setting | Outcome |
|---|---|---|---|---|
| r1 | smoke | old sampling | seed 0, 1 000 steps | exit 0; superseded, no claims |
| r2 | full | old sampling | seeds 0–9, 10 000 steps | exit 0; superseded, no claims |
| r3 | smoke | shared draws | seed 0, 1 000 steps | exit 0; checks the fix and the wrapper, no claims |
| r4 | full | shared draws | seeds 0–9, 10 000 steps | exit 0; all claims above |

r1 and r2 are listed because they were run, but they are superseded. Under the old sampling
each run drew its own noise, so the three conditions saw different samples (check 001). No
claim comes from them.

All runs went through `research/experiments/r0011-toy-runs-lpl-hebbian-only/run.sh`, a thin
wrapper around the frozen `research/experiments/toy/run.sh` and `config.yaml` (CPU). The
config and run.sh are unchanged. The simulator `src/neuroscience_project/lpl/toy.py` was
changed between r2 and r3 to share random draws across conditions; the change is recorded
in the decision log. The environment of r4 is in `runs/r4/env.json` and `run.json`.

The card's three conditions are the Fig. 2c rules at σ_y = 1 and P = 0:
- **LPL** (`lpl`): predictive + Hebbian + weight decay.
- **Hebbian-only** (`pred_off`): Hebbian + weight decay.
- **Predictive-only** (`hebb_off`): predictive + weight decay.

**Same data and budget.** Within each seed, the three conditions form one data group. Every
random draw is made once for the group and copied to the three runs: initial weights,
initial chains, cluster crossovers, the x jitter and y noise at every step, and the
validation set. So for each seed the three conditions see bit-identical inputs from the
same starting weights. They also share the learning rate and the 10 000 SGD steps, and
differ only in the update rule. `tests/test_lpl_toy.py` asserts this at every step. r4's
metrics confirm it directly: at step 0, the three conditions have equal weights in every
seed.

There are 10 seeds per condition, more than the card's minimum of 5. Every claim
aggregates all 10 per-seed `final/...` rows of r4, and no seed was left out. The same run
also produced the Fig. 2b, ED 8a and ED 8b sweeps (`runs/r4/trajectories.npz` and the
`final/` rows). Card r0015 judges them; this card does not.

Logged per condition:
- **Selectivity to the slow feature:** χ (Eq. 9), every 100 steps and at the end.
- **Output variance:** var_b z(t), every 100 steps and at the end.
- **Collapse:** the pre-registered T3 measure `window_activity`, the mean |z| over the last
  1 000 steps. mean_b |z| is also logged every 100 steps.

## Results

**Collapse (T3, pre-registered in reproduction-plan.md §2.1).** All three conditions meet
their T3 bounds, so T3 is supported.
- **LPL** stays at its fixed point. Every seed's window activity lies between the claimed
  min and max, inside the T3 band.
- **Hebbian-only** stays active. Its lowest seed (claimed min) is above the T3 lower bound.
- **Predictive-only** collapses. Activity falls to essentially zero; even the largest seed
  (claimed max) is far below the T3 threshold. Its output variance goes to zero with it
  (claimed max). The per-100-step activity trace shows every seed below the T3 threshold
  within the first fifth of training.

**Selectivity.**
- **LPL** learns the slow feature in every seed. Even its lowest seed (claimed min) is above
  the plan's 'selective' cutoff.
- **Predictive-only** has the same χ as LPL (claimed means). This does not mean it learned
  anything. χ divides by the output range, so it ignores both the scale and the sign of w.
  The collapsed weight vector is tiny, but the predictive term shrinks its y component
  faster than x, so it still points along ±x (|cos_x| ≈ 1 in every seed). Since both rules
  end along ±x and are scored on the same validation points, their χ values nearly
  coincide. **χ alone does not detect collapse.** The figure card (r0015) must show
  activity or output variance next to χ for this condition.
- **Hebbian-only** χ varies widely across seeds (claimed min and max), and the learned
  direction (cos_x in the metrics) ends anywhere between x and y. This is expected at
  σ_y = 1: the variance along x (the ±1 cluster plus a small jitter) and along y are almost
  equal, so the first principal component is nearly degenerate and the Hebbian neuron
  settles wherever the drift takes it. σ_y = 1 lies inside the band that T2 leaves unjudged
  (0.910–1.099), so no pass/fail claim is made for this χ.

**Output variance.**
- **Hebbian-only vs LPL.** Hebbian-only ends with higher output variance than LPL (claimed
  means), and in every seed. The plan's all-seed separation rule holds: Hebbian-only's
  lowest seed (claimed min) is above LPL's highest seed (claimed max). The margin is narrow,
  and this comparison is descriptive, not a pre-registered hypothesis. It fits the rules:
  without the predictive penalty, the Hebbian neuron keeps output variance from the fast y
  feature that LPL suppresses.
- **Predictive-only** output variance has collapsed to zero.

## Deviations and caveats

- **Simulator change:** `toy.py` changed after the r0008 check (shared draws per data
  group; see the decision log). The notebook trained each rule with its own unseeded data
  and initialisation. Here the rules at a grid point are paired on identical data and
  weights. This changes the realised noise, not the expected statistics.
- **Sign of w:** for LPL and predictive-only it differs across seeds (cos_x = ±1). Both signs
  are equally good solutions and χ ignores the sign, so the mean of cos_x is not meaningful
  and is not claimed.
- **Wall time:** a few seeds of r4 took longer than the others, probably because of other
  load on the machine. Wall time is not claimed. The CPU simulation is deterministic given
  the seed, so the slowdown does not affect the results.
- **r0008 smoke run:** it used the old sampling, so its numbers are superseded as well.
