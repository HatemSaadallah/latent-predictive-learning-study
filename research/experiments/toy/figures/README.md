# Single-neuron figures (card r0015): Fig. 2b, 2c, ED Fig. 8a, 8b

**Source.** Run `r4` of card r0011
(`research/experiments/r0011-toy-runs-lpl-hebbian-only/runs/r4`): seeds 0–9, 10 000 SGD steps,
the frozen `research/experiments/toy/config.yaml`. No new run was started for this card.

**Rebuild.**

    uv run python -m neuroscience_project.lpl.toy_figures \
        --run-dir research/experiments/r0011-toy-runs-lpl-hebbian-only/runs/r4 \
        --out research/experiments/toy/figures

The script reads `trajectories.npz`. Before drawing anything, it checks that the npz's final χ
equals the `final/.../selectivity` rows of `metrics.jsonl` for every (seed, run) pair. All
3 530 pairs matched.

## Files

| Figure (PNG + SVG) | Paper panel | Table view (CSV) |
|---|---|---|
| `fig2b_selectivity_vs_noise` | Fig. 2b | `.csv`, paper readings in `_paper.csv` |
| `fig2c_activity_over_training` | Fig. 2c (left) + χ over training (right, not in the paper) | `fig2c_activity_over_training.csv`, `fig2c_selectivity_over_training.csv`, `_paper.csv` |
| `ed8a_selectivity_vs_noise_crossover` | ED Fig. 8a | `.csv`, `_paper.csv` |
| `ed8b_selectivity_vs_crossover` | ED Fig. 8b | `.csv`, `_paper.csv` |

Every CSV row is one (series, x) with n_seeds, mean, s.d., SEM, min and max over the 10 seeds.
The numbers quoted below come from these tables, which are computed from r4.

## How the spread is shown

- **Thick line:** the mean over the 10 seeds.
- **Thin lines:** every seed, so no seed is hidden.
- **Band:** follows the paper's plotting code (notes §2.3, plan D-C13):
  - **± 1 s.d.** (ddof = 1) on every χ panel;
  - **± SEM** on Fig. 2c activity.

  Each figure's subtitle or panel title names its band.
- **Hollow gray markers:** the paper's curves, digitized
  (`research/papers/halvagal-zenke-2023-sources/digitized/`). Circles are LPL, squares are
  Pred. off.
  - The paper's Pred. off readings below σ_y = 0.75 are not drawn: there the gray mask picked
    up legend text, or the line lies under LPL (EVIDENCE.md §6).
  - Oja was not digitized. In the paper it lies on top of Pred. off.
- **Light gray column:** the transition grid points that plan §2 leaves unjudged (σ_y 0.910 and
  1.099; P 0.449–0.551).
- **Colours:** Pred. off (Hebbian only) and Hebb. off (predictive only) use the deck's Hebbian
  and predictive colours. Oja is dashed and Hebb. off is dotted, as in the paper.

## Qualitative comparison with the paper

**Fig. 2b (P = 0): agrees.**
- **LPL** stays selective for the slow feature at every noise level. Its seed mean lies
  between 0.70 and 0.74 across the grid; the paper's digitized line lies between 0.71 and 0.74.
- **Pred. off and Oja** match the paper's step: χ ≈ 0.73 up to σ_y = 0.754 and ≈ 0 (seed means
  ≤ 0.003) from σ_y = 1.326 on.
- **Where the drop sits.** Oja has already dropped at σ_y = 1.099 (0.002). Pred. off mostly has
  (mean 0.034, max seed 0.148). The paper's line reads 0.29 there, but that reading sits on a
  near-vertical stroke and is imprecise, and the point is unjudged. Both drops sit where the
  theory puts them (σ_y ≈ √1.01 ≈ 1.005).
- **One difference:** a single LPL seed dips to χ = 0.45 at σ_y = 32.4, which pulls the mean
  down to 0.70 there. The paper's Fig. 2b line has no dip at that point.

**Fig. 2c (σ_y = 1): agrees.**
- **LPL activity.** It rises from 0.51 at step 0 to 3.37 at step 1 000, then holds at 3.41–3.45 from step 2 000 on.
  The paper's line reads 0.48, then 3.37, then 3.42–3.45. The digitized markers sit on our mean
  line, and both agree with the fixed point w_x* ≈ 3.43 (notes §2.4).
- **Pred. off** saturates lower and is noisier than LPL: 3.22 ± 0.10 (SEM) at step 10 000,
  with single seeds between 2.44 and 3.73 from step 2 000 on. The paper shows the same ordering, with
  its line near 3.1 (visual read-off).
- **Hebb. off collapses:** 0.071 at step 1 000, 0.013 at step 2 000, and 0 (to three decimals)
  from step 5 000 on.
  - The shape matches the paper's dotted line, which also reaches ≈ 0 within the first
    ~2 000 steps.
  - The notes' visual estimate ("within a few hundred steps") is faster than both curves, so
    that estimate is loose, not a real mismatch.
- **Right panel (not in the paper):** it shows why χ must be read next to activity.
  - The collapsed Hebb. off neuron keeps χ = 0.731, the same as LPL, because χ is
    scale-invariant (r0011 result).
  - Pred. off's χ at σ_y = 1 varies widely across seeds (0.11–0.68). σ_y = 1 is the point where
    x and y have almost equal variance, so the Hebbian neuron drifts to arbitrary directions.

**ED Fig. 8a (P = 0.2): agrees, including the high-noise decline.**
- **LPL plateau:** seed means 0.71–0.74 for σ_y ≤ 22.2. The paper's plateau is 0.720–0.738.
- **High-noise decline:** the decline at the highest noise levels is there, with a wider spread.
  - **Deepest dip:** at the same grid point as the paper's, σ_y = 32.4. Ours is 0.59 ± 0.27
    (s.d.), the paper's 0.625. One of our seeds goes fully to the fast feature (χ = 0.002).
  - **Endpoint:** at σ_y = 100, ours is 0.61 ± 0.14 against the paper's 0.592.
  - At the six points in between, our means (0.68–0.72) are slightly above the paper's
    (0.67–0.71) at five and below at one (σ_y = 68.7). Both curves are irregular.
- **Pred. off and Oja** drop to ≈ 0 above σ_y ≈ 1, as in the paper.
  - Pred. off at σ_y = 1.099 is 0.09 ± 0.16 (one seed 0.49). The paper's reading there is 0.39,
    on its steep drop.
  - The paper's squares above σ_y = 1.3 sit at 0.00–0.02. That is within the digitizer's
    stroke-width error (±0.02), so it is consistent with our ≈ 0.003.

**ED Fig. 8b (σ_y = 1, P sweep): agrees.**
- LPL holds χ ≈ 0.72–0.74 up to P = 0.490 and drops to ≈ 0 from P = 0.510 on (0.027 there,
  ≤ 0.006 from P = 0.531).
- The paper's drop lies across the same three grid points (0.577 at 0.490, 0.224 at 0.510,
  0.026 at 0.531). Our drop is slightly sharper: at P = 0.490 we have 0.713, the paper 0.577.
  Both of those points are on the steep segment and inside the unjudged band.

**Overall.** All four single-neuron panels are reproduced qualitatively:
- LPL ignores the fast, high-variance feature;
- the Hebbian-only rules (Pred. off, Oja) follow the first principal component;
- predictive-only collapses;
- LPL tracks whichever feature is temporally predictable, switching at P = 0.5;
- with crossovers, LPL partly loses selectivity at the highest noise.

Pass/fail judgements against T1–T5 and T4b (plan §2.1) are left to card r0017, which writes
them as recomputable claims.

## Limits of this comparison

- The paper's 10 repetitions were unseeded (notes §2.1), so only the statistics can match, not
  the curves point by point. Single-seed events, like the dips at σ_y = 32.4, are not expected
  to coincide.
- The digitized readings carry about ±0.02 of stroke width, and readings on steep segments are
  imprecise (EVIDENCE.md §6).
- Below σ_y ≈ 0.9 our three rules coincide (identical inputs and starting weights per seed), so
  LPL is drawn under Pred. off and Oja there. The CSVs give each rule separately.
- Static images for the slides: no hover layer, and only a light theme. The CSVs are the table
  view.
