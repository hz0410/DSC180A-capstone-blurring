# Round 53 report: NA-RFM with TFG's update form

## Self-contained inputs (rebuilt in this run)

- encoder direction retrained on CamEdit pairs {'train': 221, 'val': 49, 'test': 51}: val AUC 0.998, test AUC 0.999, paired accuracy 1.000 (passes the round-50 gate)
- preservation thresholds (round 51 G1 rule, recomputed): int_dino ≥ 0.861, int_hf ≥ -0.079 and ≤ 0.120, int_ssim ≥ 0.688, bg_struct ≥ 0.844
- sanity: subject softening detected in 62/62 cases

## Smoke checks

- passed: **True**; reference reproduced (mean |Δ|): 0.288
- one-step propagation of an x0 edit (measured vs analytic):
  - step 34, recompute: 0.054 vs 0.054
  - step 34, tfg: 0.789 vs 0.789
  - step 39, recompute: 0.073 vs 0.073
  - step 39, tfg: 0.885 vs 0.885
  - step 44, recompute: 0.126 vs 0.126
  - step 44, tfg: 0.958 vs 0.958
- learned edit size at s = 1 (‖edit‖/‖x0‖): step 34: 0.0218, step 39: 0.0153, step 44: 0.0090

## Select split (configuration choice; development data)

### 10 eligible scenes

| arm | n | success (Wilson 95%) | on target | subject OK | background OK | unmeasurable | median r (px) | median \|r−3\| | median edit / ‖x0‖ |
|---|---|---|---|---|---|---|---|---|---|
| none | 10 | 0/10 (0%–28%) | 0 | 10 | 10 | 0 | 0.00 | 3.00 | – |
| learned_all_s1 | 10 | 0/10 (0%–28%) | 1 | 7 | 1 | 5 | 1.13 | 1.87 | 0.019 |
| learned_all_s3 | 10 | 0/10 (0%–28%) | 0 | 0 | 0 | 9 | 1.23 | 1.77 | 0.049 |
| learned_all_s9 | 10 | 0/10 (0%–28%) | 0 | 0 | 0 | 10 | – | – | 0.140 |
| learned_all_s27 | 10 | 0/10 (0%–28%) | 0 | 0 | 0 | 10 | – | – | 0.269 |
| learned_bg_s1 | 10 | 0/10 (0%–28%) | 1 | 9 | 1 | 5 | 1.13 | 1.87 | 0.017 |
| learned_bg_s3 | 10 | 0/10 (0%–28%) | 0 | 8 | 0 | 9 | 1.24 | 1.76 | 0.044 |
| learned_bg_s9 | 10 | 0/10 (0%–28%) | 0 | 5 | 0 | 10 | – | – | 0.121 |
| learned_bg_s27 | 10 | 0/10 (0%–28%) | 0 | 0 | 0 | 10 | – | – | 0.268 |

**Selected:** mask `bg`, s = 3 (rule: max successes; then min median |r-3|; then smaller s; then bg before all).

![select](fig_select.png)

## Test split (selected configuration; scenes reused from round 51)

### 11 eligible scenes

| arm | n | success (Wilson 95%) | on target | subject OK | background OK | unmeasurable | median r (px) | median \|r−3\| | median edit / ‖x0‖ |
|---|---|---|---|---|---|---|---|---|---|
| none | 11 | 0/11 (0%–26%) | 0 | 11 | 11 | 0 | 0.00 | 3.00 | – |
| learned | 11 | 0/11 (0%–26%) | 2 | 9 | 0 | 9 | 2.21 | 0.79 | 0.040 |
| random777 | 11 | 0/11 (0%–26%) | 0 | 8 | 0 | 11 | – | – | 0.048 |
| random778 | 11 | 0/11 (0%–26%) | 0 | 8 | 0 | 11 | – | – | 0.055 |
| random779 | 11 | 0/11 (0%–26%) | 0 | 8 | 0 | 11 | – | – | 0.047 |
| learned_recompute | 11 | 0/11 (0%–26%) | 0 | 10 | 11 | 0 | 0.25 | 2.75 | 0.049 |
| explicit | 11 | 5/11 (21%–72%) | 8 | 6 | 9 | 1 | 2.60 | 0.40 | – |
| post | 11 | 11/11 (74%–100%) | 11 | 11 | 11 | 0 | 3.03 | 0.03 | – |

### Paired comparisons (success)

| comparison | scenes | A only | B only | exact McNemar p |
|---|---|---|---|---|
| learned vs random777 | 11 | 0 | 0 | 1.000 |
| learned vs random778 | 11 | 0 | 0 | 1.000 |
| learned vs random779 | 11 | 0 | 0 | 1.000 |
| learned vs learned_recompute | 11 | 0 | 0 | 1.000 |
| learned vs explicit | 11 | 0 | 5 | 0.062 |
| learned vs post | 11 | 0 | 11 | 0.001 |

**Confirmation gate:** not passed — learned 0/11, best random 0/11 (rule: learned >= 2/n or learned - best random >= 2).

![test](fig_test.png)

## Fresh-scene confirmation

Not run: the frozen gate did not pass (bounded negative).

## Reading guide

- success = delivered blur within 3 ± 1.33 px **and** subject preserved **and** background structure kept (round 51 G1 criterion, frozen thresholds); unmeasurable counts as failure.
- `learned` vs `random*`: random edits are rescaled at every step to the learned edit's size, so a difference means blur specificity, not edit size.
- `learned` vs `learned_recompute`: the same edit carried with the old update; the difference is the effect of the update form.
- `explicit_f2` (round 51's stored F2 images) / `explicit` (run here, F3 configuration) and `post` are the explicit-target guidance and post-processing references.
