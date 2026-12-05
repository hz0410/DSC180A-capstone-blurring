# Round 53: NA-RFM steering with TFG's update form

**Research question.** Can NA-RFM and TFG control background blur during Stable Diffusion 1.5 generation while
preserving the objects and layout?

**This round's question.** In rounds 48–50, NA-RFM's late-step edits added only about 1 px of blur. Was that because
the learned direction does not cause blur, or because the sampler threw most of the edit away? Round 51 found that
NA-RFM's update rule carries only **5–13 %** of an x̂0 edit into the next latent at late steps. TFG's form,
`x_prev = DDIM(z_t, ε) + √ᾱ_prev · Δx̂0`, carries **79–96 %**. Round 53 reruns the same NA-RFM edit with TFG's update
and tests whether the learned direction now produces controlled blur that a random direction of the same edit size
does not.

Both outcomes are informative:

- **Learned beats matched random on fresh scenes.** Earlier NA-RFM results understated the method: they were a
  carry-over problem.
- **It still doesn't.** "Recognising blur ≠ producing it" holds even when the edit is carried forward in full. That
  is a stronger negative result than the report has now.

This repo holds only the new code. It imports the measurement and scoring code from the capstone repo
([evelynzhang5/DSC180-Capstone](https://github.com/evelynzhang5/DSC180-Capstone), branch `q2-steer50`), so every
number is comparable with rounds 48–51.

**Two ways to run it:**

- **Normal mode** reads the previous rounds' outputs (scenes, direction, thresholds) from the previous user's DSMLP
  folder.
- **Self-contained mode (`SELF=1`)** rebuilds all of those inputs itself, with the same code, prompts, seeds and
  rules. Use it if you can't get the previous outputs. See "Self-contained mode" below.

---

## Frozen plan (written Nov 30, 2026, before any round-53 output)

Changes after a run starts go into **Deviations** at the bottom with a date. Never edit this section silently.

**Generator.** SD 1.5, DDIM 50, CFG 7.5, 512 px, fp16 latents, fp32 VAE. The arithmetic is identical to
`steer51/target51.sample`. The `none` arm reproduces the stored references exactly, and the smoke stage checks this.

**Edit.** This is the NA-RFM activation edit from `night50.Steer`:

- The hook at layer `enc` (`down_blocks.3.resnets.1`, the round-50 direction `outputs/steer50/enc_direction.pt`)
  applies `h ← h + w‖h‖d/‖d‖` with w = 0.7.
- The edit is `term = s · (x̂0_hooked − x̂0_clean)`, computed from batch-1 conditional calls.
- It is added to x̂0 at steps **34–44**, the same window as explicit-target guidance (F2/F3). Steps 45–49 are
  unedited.
- The step is then taken with the chosen update form: `tfg` (new) or `recompute` (rounds 48–50).

**Matched random controls.** At every edited step, the random direction's edit is rescaled to the norm of the learned
edit computed at the same latent. This makes the output change equal in size by construction, which follows the
round 50/51 lesson that controls must be matched on output change, not on feature norm. Seeds are 777, 778 and 779.

**Masks.** `all` (edit everywhere) or `bg`. The `bg` mask multiplies the edit by 1 − the feathered subject mask,
mean-pooled to 64×64.

**Measurement.** This is round 51's repaired criterion (`steer51/pres52.Pres`, thresholds frozen in
`outputs/steer51/d/pres/pres.json`). A case is a **success** only if all three hold:

- delivered background blur r is within 3 ± 1.33 px (disk fit in linear light, on the scene's frozen tiles);
- the subject is preserved (interior DINO, high-frequency ratio both sides, SSIM);
- the background structure is kept.

Unmeasurable counts as a failure. Every eligible scene is in the denominator.

**Stages.**

| stage | data | arms | output | decision |
|---|---|---|---|---|
| smoke | train scene t01a (never scored) | none; learned s = 3 | `smoke.json` | Stop unless the reference reproduces (mean \|Δ\| ≤ 0.5), `core53.step` equals `target51.step` exactly, measured one-step propagation matches the analytic value (±0.01) for both forms, and w = 0 gives a zero edit |
| select | steer51 **select** split (10 eligible) | none; learned × {all, bg} × s ∈ {1, 3, 9, 27} | `select/selection.json` | Pick the configuration with the most successes, then the smallest median \|r − 3\|, then the smaller s, then bg before all |
| test | steer51 **test** split (11 eligible) | none; learned; random777/778/779 (matched); learned with the old `recompute` update; F2's stored explicit-target output; post-processing | `test/summary.json`, `test/gate.json` | **Gate:** run the confirmation if learned succeeds on ≥ 2 scenes, or beats the best random by ≥ 2 |
| confirm | 24 **fresh** prompts (`prompts53.py`, seeds 701–724, nouns checked against every earlier list) | learned; random777; explicit-target guidance (F3 configuration); post-processing | `confirm/summary.json` | Run once, with nothing chosen after it. This is the reportable result |

The select and test scenes were already used in round 51, so they are development data. Only `confirm` is fresh. If
the gate fails, the run stops and the result is reported as a bounded negative. `FORCE_CONFIRM=1` overrides the gate;
the override is recorded and must be listed under Deviations.

**Comparisons reported** (exact McNemar on paired scene successes, Wilson 95 % intervals):

- learned vs each matched random: is the direction blur-specific?
- learned (tfg) vs learned (recompute): what does the update form change?
- learned vs explicit-target guidance and post-processing: how does it compare with the best known alternatives?

**Budget.** The ledger is at `outputs/steer53/ledger.json`. Caps are sized for a GTX 1080 Ti: smoke 0.3, select
2.5, test 2.5 and confirm 3.0 GPU-h, for at most 8.3 GPU-h in total. Each stage stops at its cap and resumes on
rerun. `CAP_SCALE` multiplies every cap; try `CAP_SCALE=0.5` on an A30.

**Not tested here:** other layers (`LAYER=mid` works but is a separate run), other windows, combining with noise
alignment, and refocusing.

---

## Before you run (normal mode only; for self-contained mode skip to "Self-contained mode")

You need the **capstone repo on branch `q2-steer50` together with its `outputs/`**. Those outputs are not in git; they
live in the previous user's DSMLP home. The launcher checks for these paths and stops with a list if any are missing:

| path inside the capstone checkout | made by |
|---|---|
| `outputs/pareto48L/` | round 49 (`night49.sh`) |
| `outputs/steer50/enc_direction.pt` | round 50 (`night50.sh`) |
| `outputs/steer51/d/manifest.json`, `scenes/` (train scenes) | round 51 (`gen51.sh`) |
| `outputs/steer51/d/select/`, `outputs/steer51/d/test/` (manifests, scenes, regions) | round 51 (`gen51e.sh`) |
| `outputs/steer51/d/pres/pres.json` | round 51 G1 (`pres52.sh`) |
| `outputs/steer51/d/target_tfg/test/` (optional, for the `explicit_f2` arm) | round 51 F2 (`target51.sh`) |

The quickest route is to copy them from the previous user's folder. Run this on the DSMLP login node; they need to
give you read access first:

```bash
OLD=/dsmlp/workspaces-fs05/DSC180A_FA26_001/home/<their-user>/DSC180-Capstone/outputs
mkdir -p ~/DSC180-Capstone/outputs
cp -r $OLD/pareto48L $OLD/steer50 $OLD/steer51 ~/DSC180-Capstone/outputs/
```

If you can't get them, use **self-contained mode** instead.

---

## Self-contained mode (`SELF=1`)

This mode needs only the capstone **code** (branch `q2-steer50`) and internet access from the pod. It rebuilds every
input in four extra stages before smoke, using the code paths and rules of rounds 48–51 (`narfm53/selfdata53.py`):

| stage | what it rebuilds | how (unchanged rule from) | cap |
|---|---|---|---|
| data | CamEdit50K focal-shard sharp/blurred pairs (~321 pairs, split by scene) | round 48 `data48.build`: downloads ~4 GB once and deletes it after extracting | 1.5 GPU-h (used 0.17 on a 1080 Ti) |
| direction | the NA-RFM encoder direction | round 50 `collect_enc` + `fit_dir` (DualRFM). **Gate:** test AUC ≥ 0.75 and paired accuracy ≥ 0.70, otherwise it stops | 0.8 GPU-h (used 0.18) |
| scenes | unsteered references + frozen masks/tiles for prompts51 train (until 31 eligible), select and test | round 51 sampler arithmetic + round 48 region pipeline, same prompts and seeds | 1.6 GPU-h (about 75 s per scene on a 1080 Ti, 56 scenes) |
| thresholds | "subject preserved" / "background kept" thresholds | round 51 G1 rule: 1st/99th percentiles of the should-pass cases on the first 31 eligible train scenes. Also reports a softening-detection sanity check | 0.6 GPU-h |

After that, smoke → select → test → confirm run exactly as in normal mode. In the test stage it runs explicit-target
guidance itself (arm `explicit`), because round 51's stored F2 images aren't available.

All outputs go to `$CAPSTONE/outputs/steer53_self/`; the rebuilt inputs are in `data/`. The total cap is 12.8 GPU-h
on a 1080 Ti; expect two or three pod sessions, because each pod is limited to 6 hours.

**How it relates to the report.** Sampling is deterministic, so the rebuilt scenes should be the same images round 51
used. The direction and thresholds are retrained with the same rules, but they won't be bit-identical to round
50/51's. Compare against your report's numbers as a **replication**, not the identical baseline. The report's first
section prints the rebuilt direction's AUC and the recomputed thresholds next to the results.

**Disk.** The CamEdit download needs about 4 GB free during the data stage, and less afterwards. Run from the course
workspace (normal pods with `-W`), not the 10 GB home folder.

**Commands** (same as below, with `SELF=1` added):

```bash
SELF=1 SMOKE=1 bash ~/zhw/run53.sh        # rebuilds inputs, then the smoke checks (~1-3 GPU-h; resumable)
SELF=1 bash ~/zhw/run53.sh                # everything
```

---

## Running

### 1. Put both repos on DSMLP (login node)

```bash
ssh -i ~/.ssh/id_ed25519_dsmlp $USER@dsmlp-login.ucsd.edu
cd ~                                   # or your course workspace
git clone https://github.com/evelynzhang5/DSC180-Capstone.git
git -C DSC180-Capstone checkout q2-steer50
# this repo: push it to GitHub and clone it, or copy it from your laptop:
#   rsync -az -e "ssh -i ~/.ssh/id_ed25519_dsmlp" zhw/ $USER@dsmlp-login.ucsd.edu:~/zhw/
```

Then copy the outputs (above), or plan to use `SELF=1`. Run `bash ~/zhw/run53.sh` only inside a pod.

### 2. Smoke test in an interactive pod (about 5–10 min)

```bash
launch-scipy-ml.sh -W DSC180A_FA26_001 -g 1 -c 8 -m 32      # add -v a30 -l gpu-class=medium (and drop -W) for an A30
# inside the pod:
SMOKE=1 bash ~/zhw/run53.sh
cat ~/DSC180-Capstone/outputs/steer53/smoke.json
```

Before going on, check these in `smoke.json`:

- `"ok": true`
- `none_vs_stored_mean_abs` is 0
- under `propagation`, the `tfg` coefficient is about 0.8–0.96 and the `recompute` one about 0.05–0.13 (round 51 measured 79–96 % and 5–13 %)
- `scale[].learned_rel_s1`, the learned edit's size per unit s, is recorded

If the smoke stage fails, the driver writes `smoke_failed.json` and stops.

> **First-run tip.** If the pod can't reach Hugging Face models offline, run once with `HF_HUB_OFFLINE=0` to fill
> `$HOME/hf-cache`.

### 3. Full run in a background pod

```bash
source /opt/launch-sh/lib/kubevars.sh
mkdir -p ~/runs
launch-scipy-ml.sh -W DSC180A_FA26_001 -g 1 -c 8 -m 32 -B -N r53 -- \
  bash -c 'bash $HOME/zhw/run53.sh > $HOME/runs/r53.txt 2>&1'
tail -f ~/runs/r53.txt                 # progress (no metrics are printed, on purpose)
kubectl delete pod r53                 # when "##### ALL DONE" appears; finished pods hold the GPU quota
```

Each stage resumes where it stopped, so after the 6-hour pod limit or a crash, just launch it again.

### If the run stops early

The last lines of the log tell you why:

| log ends with | meaning | do |
|---|---|---|
| `##### ALL DONE` | finished | read `report/report.md` |
| `STOPPED EARLY: a stage reached its GPU-hour cap` | budget cap (exit 3) | `git pull` (if the caps were raised) and relaunch the same command |
| `STOPPED: the retrained direction failed the recognition gate` | direction gate (exit 4) | a finding; do not continue |
| `DRIVER FAILED` | crash | send the traceback |
| nothing new, pod gone | 6-hour pod limit | relaunch the same command |

Relaunch with `>>` so the log is appended, not overwritten:

```bash
kubectl delete pod r53
launch-scipy-ml.sh -W DSC180A_FA26_001 -g 1 -c 8 -m 32 -B -N r53 -- \
  bash -c 'mkdir -p $HOME/runs; SELF=1 bash $HOME/zhw/run53.sh >> $HOME/runs/r53.txt 2>&1'
``` To run one stage
at a time, use `MODE=select bash run53.sh`, then `MODE=test`, then `MODE=confirm`.

**Expected time.** It depends on the GPU. On an A30, roughly 15–25 s per steered sample:

- select: 90 samples
- test: 66 samples
- confirm: about 100 samples plus guided runs

On a 1080 Ti, measured: about 75 s per reference scene. Steered samples cost about as much again, so plan on 6–9 GPU-h
for the main stages plus about 2 GPU-h for the self-contained inputs. The ledger caps stop any overrun.

---

## Outputs and analysis

Everything is written to `$CAPSTONE/outputs/steer53/`:

```
smoke.json                     checks above
select/cases.json              every select case: arm config, r, subject/background verdicts, edit size, timing
select/selection.json          frozen choice + per-configuration summary
select/<scene>/<arm>.png       images
test/cases.json, summary.json, gate.json, test/<scene>/*.png
confirm/cases.json, summary.json (or skipped.json), confirm/<scene>/*.png
report/report.md, fig_select.png, fig_test.png, fig_confirm.png      <- start here
ledger.json
```

Pull the small files back to your laptop:

```bash
rsync -az -e "ssh -i ~/.ssh/id_ed25519_dsmlp" --include='*/' --include='*.json' --include='*.md' \
  --include='report/*' --exclude='*' $USER@dsmlp-login.ucsd.edu:DSC180-Capstone/outputs/steer53/ results_local/
python narfm53/report53.py results_local      # rebuilds report.md and figures locally (CPU)
```

**How to read the result:**

| what you see | what it means |
|---|---|
| select: delivered r rises with s, learned succeeds at some s | The update form was the bottleneck: the edit now survives |
| test: learned > matched random (paired), gate passes; confirm: learned > random777 | The learned direction is blur-specific under TFG's update. This reverses the round 48–51 NA-RFM conclusion for this layer and window |
| learned ≈ random, both reach blur | The blur comes from edit size, not the learned direction: "recognition ≠ intervention" stands |
| learned (tfg) ≫ learned (recompute) | Quantifies how much the old update hid |
| learned < explicit / post-processing | Even if it works, it isn't better than the known alternatives. Report it as a capability, not an improvement |

**Look at the images before trusting the scores.** Open the per-scene PNGs, ideally in a blinded order. Then report
both the scores and your visual labels, as round 51 did.

---

## Tests (laptop, CPU, no GPU)

```bash
pip install -r requirements-dev.txt
python -m pytest -q tests                                        # 18 tests
CAPSTONE=/path/to/q2-steer50/checkout python -m pytest -q tests  # + checks fresh prompts against every earlier list
```

The tests use a fake SD with a real DDIM schedule. They check that:

- the unsteered sampler is bit-identical to round 51's arithmetic;
- edits happen only inside the window;
- one-step propagation matches the analytic coefficients (and TFG carries more than 5× more than recompute);
- random edits are matched to the learned edit's size at every step;
- masking works;
- Wilson and McNemar reproduce round 51's published numbers;
- the selection rule and the gate behave as specified;
- the report builds from synthetic outputs.

## Files

| file | role |
|---|---|
| `narfm53/core53.py` | sampler, activation edit, both update forms, matched random, decision rules (no capstone imports, unit-tested) |
| `narfm53/steer53.py` | GPU driver: stages, scoring, ledger, resumable stores |
| `narfm53/selfdata53.py` | self-contained mode: CamEdit pairs, direction, scenes, thresholds |
| `narfm53/prompts53.py` | 24 fresh confirmation prompts + overlap check |
| `narfm53/report53.py` | CPU report: tables, paired tests, figures |
| `narfm53/analysis53.py` | CPU result figures: dose-response, outcome per arm, update-form comparison, image grid |
| `narfm53/plot_inputs53.py` | CPU diagnostics of the self-contained inputs (CamEdit pairs, scenes, GPU budget, measurement tiles) |
| `run53.sh` | pod launcher with prerequisite checks |
| `tests/test_core53.py` | CPU tests |

## Results (self-contained run, Nov 30, 2026; GTX 1080 Ti, 6.2 GPU-h)

**Bounded negative.** Carried with TFG's update, the NA-RFM edit reaches the image, but as a change of background
content, not as blur. A random direction of the same edit size does the same.

| arm (test split, 11 scenes) | success | blur measurable | median background structure |
|---|---|---|---|
| learned direction, new rule (bg mask, s = 3) | 0/11 | 2/11 (r = 2.6, 1.8 px) | 0.67 |
| matched random ×3, new rule | 0/33 | 0/33 | 0.62–0.65 |
| learned direction, old rule | 0/11 | 11/11 (median r = 0.25 px) | 0.96 |
| explicit-target guidance | 5/11 | 10/11 (median r = 2.6 px) | 0.89 |
| post-processing | 11/11 | 11/11 (r = 3.0 px) | 1.00 |

- **Inputs rebuilt.** CamEdit gave 321 pairs (round 48's numbers exactly). The direction reached test AUC 0.999 and
  paired accuracy 1.00. Recomputed thresholds caught subject softening in 62/62 cases.
- **Smoke.** The measured one-step carry-over matched the analytic values: 5 / 7 / 13 % (old rule) and 79 / 88 / 96 %
  (new rule) at steps 34 / 39 / 44. The reference reproduced to mean |Δ| 0.29, within the 0.5 tolerance; fp16 runs
  across pod sessions are not bit-identical.
- **Select.** All eight learned configurations scored 0/10. As s grows, background structure falls (median 0.78 →
  0.33) and blur becomes unmeasurable (5/10 → 10/10).
- **Test.** Learned vs each matched random: 0–0 discordant, p = 1. The gate failed (learned 0/11), so the
  fresh-scene confirmation was not run, as frozen.
- **Visual check** (`analysis/fig_test_examples.png`). Learned and random edits redraw textures, swap objects and
  change sign text. They do not defocus.

Reading: the old rule hid the edit, carrying only about 0.25 px of blur. Carrying it in full shows the learned
direction is not a blur intervention at these strengths. Its output is indistinguishable from a random direction of
equal size. "Recognising blur ≠ producing it" holds even without the update-rule handicap.

## Deviations

- **Nov 30, 2026 (before any steering output).** The first self-contained run stopped at the scenes stage's 0.8
  GPU-h cap after 38 of 56 scenes (1080 Ti: about 75 s per scene, about twice the estimate). The stage caps were
  raised to the values above, and budget stops now exit with code 3 instead of printing `ALL DONE`. No arm, threshold
  or decision rule changed; data and direction outputs are reused as they are.
- **Nov 30, 2026 (after the run, reporting only).** `report53.py` crashed on a negative error bar: a Wilson
  round-off at 0 successes. Fixed, and the report was rebuilt from the saved results on a laptop; no result changed.
- **Caveat on selection (noted after the run).** The frozen rule picked bg, s = 3 on its median |r − 3|, which came
  from 1 measurable scene out of 10. Every configuration had 0 successes, so a different pick (e.g. s = 1, 5
  measurable) could not have passed the gate on the select evidence. A future rule should rank by measurable count
  before |r − 3|.
