"""Round 53 driver (GPU): does the NA-RFM activation edit produce controlled background blur once the edit is carried
forward with TFG's update form? Plan, arms, splits and decision rules are frozen in README.md (section "Frozen plan").

Stages (MODE, comma-separated; default all four, each resumable and skipped when its output exists):
  smoke    train scene t01a: sampler reproduces the stored reference, core53.step == target51.step, measured
           one-step propagation matches the analytic coefficient for both update forms, hook neutrality (w = 0)
  select   steer51 select split (10 eligible scenes): learned direction x {all, bg} x S_GRID with UPDATE=tfg;
           frozen selection rule -> selection.json
  test     steer51 test split (11 eligible scenes), selected configuration: learned (tfg), 3 matched random
           directions (tfg), learned with the old recompute update, plus F2's stored explicit-target output and
           post-processing, scored the same way; frozen gate -> gate.json
  confirm  24 fresh prompts (prompts53), only if the gate passes (FORCE_CONFIRM=1 overrides and is recorded):
           learned (tfg), matched random 777, explicit-target guidance (F3 configuration), post-processing
SELF=1 (self-contained mode, selfdata53.py) first rebuilds every input instead of reading the previous user's outputs:
  data -> direction -> scenes -> thresholds, then the four stages above; outputs go to outputs/steer53_self/, and the
  test stage runs explicit-target guidance itself (arm 'explicit') instead of scoring F2's stored images.
Scoring everywhere: steer51/pres52.Pres with the frozen G1 thresholds (outputs/steer51/d/pres/pres.json):
success = |r - 3| <= 1.33 and subject preserved (interior DINO, HF both sides, SSIM) and background structure kept.

usage (from this repo, on a DSMLP GPU pod):
  CAPSTONE=$HOME/DSC180-Capstone python narfm53/steer53.py          # see run53.sh
env: CAPSTONE (q2-steer50 checkout), SELF, MODE, LAYER (default enc), FORCE_CONFIRM, OUT53
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAP = Path(os.environ.get("CAPSTONE", Path.home() / "DSC180-Capstone")).resolve()
os.environ.setdefault("P48_OUT", str(CAP / "outputs" / "pareto48L"))
os.environ["UPDATE"] = "tfg"                       # target51 reads this at import (used for the explicit-target arm)
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CAP / "steering" / "steer51"))
import core53 as K      # noqa: E402
import prompts53       # noqa: E402
import selfdata53 as SD53  # noqa: E402
import target51 as T   # noqa: E402  (imports eval51 -> night50 -> pareto48 modules)
import pres52 as Pm    # noqa: E402
import prompts51       # noqa: E402
import prompts48       # noqa: E402  (on sys.path via night50)
import narfm48         # noqa: E402
import numpy as np     # noqa: E402
import torch           # noqa: E402
from PIL import Image  # noqa: E402

E, N, C = T.E, T.N, T.C
Mx = N.Mx
SELF = os.environ.get("SELF", "0") == "1"
OUT = Path(os.environ.get("OUT53", N.P48L.parent / ("steer53_self" if SELF else "steer53")))
DATA = OUT / "data"                                # self-contained inputs (SELF=1 only)
N.OUT = OUT                                        # night50.Ledger writes <OUT>/ledger.json
# GPU-hour caps per stage, sized for a GTX 1080 Ti (about 75 s per reference scene, 60-90 s per steered sample);
# CAP_SCALE multiplies all of them (e.g. CAP_SCALE=0.5 on an A30). A stage that reaches its cap stops the run with
# exit code 3 ("budget"); rerunning resumes, so raising a cap and relaunching continues where it stopped.
_SCALE = float(os.environ.get("CAP_SCALE", "1"))
N.CAP = {k: v * _SCALE for k, v in dict(smoke=0.3, select=2.5, test=2.5, confirm=3.0, data=1.5, direction=0.8,
                                         scenes=1.6, thresholds=0.6).items()}
N.CAP_TOTAL, N.RESERVE = (12.8 if SELF else 8.3) * _SCALE, 0.0
BUDGET_EXIT, GATE_EXIT = 3, 4
MODES = os.environ.get("MODE", ("data,direction,scenes,thresholds," if SELF else "")
                       + "smoke,select,test,confirm").split(",")
LAYER = os.environ.get("LAYER", "enc")
FORCE = os.environ.get("FORCE_CONFIRM", "0") == "1"
DEV = "cuda"


def log(msg):
    C.log(f"[steer53] {msg}")


def jread(p, d=None):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else d


def jwrite(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, default=float))


def save(a, p):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(a).astype(np.uint8)).save(p)


def load_png(p):
    return np.asarray(Image.open(p).convert("RGB")).astype(np.float64)


# ---------------------------------------------------------------- where inputs come from
def split_dir(split):
    """Scenes of a split: the previous user's steer51 data (normal mode) or DATA (SELF=1)."""
    if SELF:
        return DATA / split
    return E.D if split == "train" else E.D / split


def thresholds_path():
    return (DATA if SELF else E.D) / "pres" / "pres.json"


def direction_path():
    if SELF:
        return DATA / "direction" / "enc_direction.pt"
    if LAYER == "enc":
        return N.P48L.parent / "steer50" / "enc_direction.pt"
    return N.P48L / "narfm" / "directions.pt"


def manifest(split):
    return jread(split_dir(split) / "manifest.json")["scenes"]


def scenes(split):
    """(eligible ids, excluded ids, manifest), with the study-3 eligibility rule."""
    man = manifest(split)
    ok = sorted(c for c, v in man.items() if v["subj_area"] >= 0.005 and v["bg_area"] >= 0.02)
    return ok, sorted(set(man) - set(ok)), man


def load_scene(split, cid):
    d = split_dir(split) / "scenes" / cid
    R = Mx.load_regions(d / "regions.npz")
    al = torch.from_numpy(Mx.feather(R["subject"])[..., 0]).float().to(DEV)
    return d, R, al


# ---------------------------------------------------------------- context
class Ctx:
    def __init__(self):
        self.rn = N.RN.Ctx()
        self.sd, self.M = self.rn.sd, self.rn.M
        self.A = E.Asc(self.sd, self.M)
        self.P = Pm.Pres(self.A, self.M)
        self.Mx = Mx
        assert LAYER in C.LAYERS, (LAYER, list(C.LAYERS))
        assert not SELF or LAYER == "enc", "self-contained mode trains the encoder direction only (LAYER=enc)"
        self._th = self._dl = None
        self.d_rand = {}

    @property
    def th(self):
        if self._th is None:
            self._th = jread(thresholds_path())["thresholds"]
        return self._th

    @property
    def d_learned(self):
        if self._dl is None:
            d = torch.load(direction_path(), map_location="cpu")
            d = d[LAYER] if isinstance(d, dict) else d
            self._dl = K.unit(d).to(DEV)
            self.d_rand = {s: C.seeded_random_direction(self._dl.numel(), s).to(DEV) for s in K.RAND_SEEDS}
        return self._dl

    def run(self, prompt, seed, arm, al):
        m_bg = K.bg_mask64(al) if arm.mask == "bg" else None
        dl = self.d_learned if arm.active else None
        return K.sample(self.sd, prompt, seed, arm, layer=LAYER, d_learned=dl,
                        d_random=self.d_rand.get(arm.seed), m_bg=m_bg, cfg=C.CFG)

    def score(self, y, x, R, al):
        s = self.P.score(y, x, R, al)
        th = self.th
        s["subject_ok"] = bool(s["int_dino"] >= th["int_dino"]["lo"] and
                               th["int_hf"]["lo"] <= s["int_hf"] <= th["int_hf"]["hi"] and
                               s["int_ssim"] >= th["int_ssim"]["lo"])
        s["bg_ok"] = bool(s["bg_struct"] >= th["bg_struct"]["lo"])
        s["on_target"] = bool(np.isfinite(s["r"]) and abs(s["r"] - K.T_BLUR) <= K.TOL)
        s["success"] = bool(s["on_target"] and s["subject_ok"] and s["bg_ok"])
        return s


def info_summary(info):
    med = lambda v: float(np.median(v)) if v else None
    return dict(edited_steps=len(info["steps"]), x0_rel_med=med(info["x0_rel"]),
                learned_rel_med=med(info["learned_rel"]), rescale_med=med(info["rescale"]))


class Store:
    """Resumable list of scored cases, keyed by (case, arm)."""

    def __init__(self, path, meta):
        self.path = Path(path)
        self.d = jread(self.path) or dict(meta, cases=[])
        self.done = {(c["case"], c["arm"]) for c in self.d["cases"]}

    def has(self, cid, arm):
        return (cid, arm) in self.done

    def add(self, rec):
        self.d["cases"].append(rec)
        self.done.add((rec["case"], rec["arm"]))
        jwrite(self.path, self.d)

    def cases(self):
        return self.d["cases"]


# ---------------------------------------------------------------- smoke
def state_at(sd, prompt, seed, kstop):
    """Unedited sampler state just before the update at step kstop: (zf, e, x0, t)."""
    uncond, cond = sd.embed([""]), sd.embed([prompt])
    z = sd.init_latent(seed)
    for k, t in enumerate(sd.ts):
        out = sd.eps(torch.cat([z, z]), t, torch.cat([uncond, cond]))
        eu, ec = out[:1].float(), out[1:2].float()
        e = eu + C.CFG * (ec - eu)
        a = sd.alpha_at(k)
        zf = z.float()
        x0 = (zf - (1 - a) ** 0.5 * e) / a ** 0.5
        if k == kstop:
            return zf, e, x0, t, cond
        z = K.step(sd, k, t, zf, e, x0, x0, "tfg").to(sd.dt)
    raise ValueError(kstop)


@torch.no_grad()
def smoke(X, L):
    sd = X.sd
    man = manifest("train")
    cid = sorted(man)[0]
    m = man[cid]
    d, R, al = load_scene("train", cid)
    y = load_png(d / "final.png")
    res = dict(case=cid, layer=LAYER, self_contained=SELF, checks={})
    ok = True
    t0 = time.time()
    x, _ = X.run(m["prompt"], m["seed"], K.Arm("none"), al)
    res["s_none"] = time.time() - t0
    dev = float(np.abs(x.astype(np.float64) - y).mean())
    res["checks"]["none_vs_stored_mean_abs"] = dev
    ok &= dev <= 0.5
    res["propagation"], res["scale"] = [], []
    g = torch.Generator(device="cpu").manual_seed(53)
    for k in (34, 39, 44):
        zf, e, x0, t, cond = state_at(sd, m["prompt"], m["seed"], k)
        delta = torch.randn(x0.shape, generator=g).to(x0.device)
        delta = delta / delta.norm() * 0.01 * x0.norm()
        for upd in ("recompute", "tfg"):
            mine = K.step(sd, k, t, zf, e, x0, x0 + delta, upd)
            ref = T.step(sd, k, t, zf, e, x0, x0 + delta, upd)
            same = float((mine - ref).abs().max())
            dz = mine - K.step(sd, k, t, zf, e, x0, x0, upd)
            coef = float((dz * delta).sum() / (delta * delta).sum())
            ana = K.analytic_coef(sd, k, upd)
            res["propagation"].append(dict(k=k, update=upd, coef=coef, analytic=ana, max_abs_vs_target51=same))
            ok &= same == 0.0 and abs(coef - ana) <= 0.01
        a = sd.alpha_at(k)
        zlat = zf.to(sd.dt)
        terms = K.edit_terms(sd, zlat, t, cond, a, LAYER, {"learned": X.d_learned, "r777": X.d_rand[777]}, K.W_FEAT)
        zero = K.edit_terms(sd, zlat, t, cond, a, LAYER, {"learned": X.d_learned}, 0.0)["learned"]
        x0n = float(x0.norm())
        res["scale"].append(dict(k=k, learned_rel_s1=float(terms["learned"].norm()) / x0n,
                                 random777_rel_s1=float(terms["r777"].norm()) / x0n,
                                 w0_rel=float(zero.norm()) / x0n))
        ok &= float(zero.norm()) / x0n <= 1e-4
    t1 = time.time()
    xl, info = X.run(m["prompt"], m["seed"], K.Arm("learned", "learned", s=K.S_GRID[1]), al)
    res["s_learned"] = time.time() - t1
    res["learned_s3_info"] = info_summary(info)
    res["learned_s3_changed_mean_abs"] = float(np.abs(xl.astype(np.float64) - y).mean())
    res["ok"] = bool(ok)
    L.tick()
    jwrite(OUT / ("smoke.json" if ok else "smoke_failed.json"), res)
    log(f"smoke: {'passed' if ok else 'FAILED'}; none vs stored {dev:.3f}; scale at s=1 "
        f"{[round(s['learned_rel_s1'], 4) for s in res['scale']]}; {res['s_learned']:.0f} s per learned sample")
    if not ok:
        raise SystemExit("smoke failed: see outputs/steer53/smoke_failed.json")


# ---------------------------------------------------------------- select
def select_arms():
    arms = [K.Arm("none")]
    for mask in K.MASKS:
        for s in K.S_GRID:
            arms.append(K.Arm(f"learned_{mask}_s{s:g}", "learned", s=s, mask=mask))
    return arms


def run_scene_arms(X, L, stage, store, split, cid, prompt, seed, y, R, al, arms, odir):
    for arm in arms:
        if store.has(cid, arm.name):
            continue
        if L.left(stage) <= 0:
            return False
        t0 = time.time()
        x, info = X.run(prompt, seed, arm, al)
        x = x.astype(np.float64)
        save(x, odir / f"{arm.name}.png")
        rec = dict(split=split, case=cid, arm=arm.name, cfg=arm.cfg(), **info_summary(info),
                   **X.score(y, x, R, al), seconds=time.time() - t0)
        if arm.kind == "none":
            rec["none_vs_reference_mean_abs"] = float(np.abs(x - y).mean())
        store.add(rec)
        L.tick()
    return True


def do_select(X, L):
    cids, bad, man = scenes("select")
    store = Store(OUT / "select" / "cases.json", dict(split="select", scenes=cids, excluded=bad, layer=LAYER,
                                                       window=K.WINDOW, w=K.W_FEAT, s_grid=K.S_GRID))
    arms = select_arms()
    for i, cid in enumerate(cids):
        d, R, al = load_scene("select", cid)
        y = load_png(d / "final.png")
        if not run_scene_arms(X, L, "select", store, "select", cid, man[cid]["prompt"], man[cid]["seed"], y, R, al,
                              arms, OUT / "select" / cid):
            log("select budget reached; stopping (rerun to resume after raising the cap in the README)")
            return None
        log(f"select {i + 1}/{len(cids)} {cid} done ({L.total():.2f} GPU-h)")
    cs = store.cases()
    summ = {(a.mask, a.s): K.summarize(cs, a.name) for a in arms if a.kind == "learned"}
    best = K.select_config(summ)
    sel = dict(selected=dict(mask=best[0], s=best[1]), rule="max successes; then min median |r-3|; then smaller s; "
               "then bg before all", summary={f"{m}_s{s:g}": v for (m, s), v in summ.items()},
               none=K.summarize(cs, "none"), n_scenes=len(cids))
    jwrite(OUT / "select" / "selection.json", sel)
    log(f"select: SELECTED mask={best[0]} s={best[1]:g}")
    return sel


# ---------------------------------------------------------------- test
def test_arms(mask, s):
    arms = [K.Arm("none"), K.Arm("learned", "learned", s=s, mask=mask)]
    arms += [K.Arm(f"random{sd}", "random", s=s, mask=mask, seed=sd) for sd in K.RAND_SEEDS]
    arms.append(K.Arm("learned_recompute", "learned", s=s, mask=mask, update="recompute"))
    return arms


def paired(cs, a, b):
    sa = {c["case"]: c["success"] for c in cs if c["arm"] == a}
    sb = {c["case"]: c["success"] for c in cs if c["arm"] == b}
    common = sorted(set(sa) & set(sb))
    n10 = sum(sa[c] and not sb[c] for c in common)
    n01 = sum(sb[c] and not sa[c] for c in common)
    return dict(a=a, b=b, n=len(common), a_only=n10, b_only=n01, p_exact=K.mcnemar_exact(n10, n01))


def do_test(X, L):
    sel = jread(OUT / "select" / "selection.json")["selected"]
    mask, s = sel["mask"], sel["s"]
    cids, bad, man = scenes("test")
    store = Store(OUT / "test" / "cases.json", dict(split="test", scenes=cids, excluded=bad, layer=LAYER,
                                                     selected=sel))
    arms = test_arms(mask, s)
    for i, cid in enumerate(cids):
        d, R, al = load_scene("test", cid)
        y = load_png(d / "final.png")
        od = OUT / "test" / cid
        if not run_scene_arms(X, L, "test", store, "test", cid, man[cid]["prompt"], man[cid]["seed"], y, R, al,
                              arms, od):
            log("test budget reached; stopping")
            return None
        if not store.has(cid, "post"):
            tgt = T.target_of(np.ascontiguousarray(y.astype(np.uint8)), al).permute(1, 2, 0).cpu().numpy()
            save(tgt, od / "post.png")
            store.add(dict(split="test", case=cid, arm="post", **X.score(y, tgt.astype(np.float64), R, al)))
        if SELF:                                    # no stored F2 images: run explicit-target guidance (F3 config)
            if not store.has(cid, "explicit"):
                if L.left("test") <= 0:
                    log("test budget reached; stopping")
                    return None
                t0 = time.time()
                tgt = T.target_of(np.ascontiguousarray(y.astype(np.uint8)), al)
                g, _ = T.sample(X.sd, X.A, man[cid]["prompt"], man[cid]["seed"], (tgt / 255)[None], T.ARMS["g3"])
                g = g.astype(np.float64)
                save(g, od / "explicit.png")
                store.add(dict(split="test", case=cid, arm="explicit", **X.score(y, g, R, al),
                               seconds=time.time() - t0))
                L.tick()
        else:
            f2 = E.D / "target_tfg" / "test" / cid / "g3_final.png"
            if f2.exists() and not store.has(cid, "explicit_f2"):
                store.add(dict(split="test", case=cid, arm="explicit_f2", source=str(f2),
                               **X.score(y, load_png(f2), R, al)))
        log(f"test {i + 1}/{len(cids)} {cid} done ({L.total():.2f} GPU-h)")
    cs = store.cases()
    ex = "explicit" if SELF else "explicit_f2"
    names = [a.name for a in arms] + ["post", ex]
    summ = {a: K.summarize(cs, a) for a in names if any(c["arm"] == a for c in cs)}
    pairs = [paired(cs, "learned", f"random{sd}") for sd in K.RAND_SEEDS]
    pairs += [paired(cs, "learned", "learned_recompute"), paired(cs, "learned", ex), paired(cs, "learned", "post")]
    gate = K.confirm_gate(summ, len(cids))
    jwrite(OUT / "test" / "summary.json", dict(selected=sel, summary=summ, paired=pairs))
    jwrite(OUT / "test" / "gate.json", gate)
    log(f"test: gate {'PASSED' if gate['run'] else 'not passed'} ({gate['rule']})")
    return gate


# ---------------------------------------------------------------- confirm
def do_confirm(X, L):
    gate = jread(OUT / "test" / "gate.json")
    if not (gate["run"] or FORCE):
        jwrite(OUT / "confirm" / "skipped.json", dict(gate=gate, reason="gate not passed; bounded negative"))
        log("confirm skipped: gate not passed (set FORCE_CONFIRM=1 to run anyway; it is recorded)")
        return
    bad = prompts53.overlap_check(prompts48, prompts51)
    if bad:
        raise SystemExit(f"prompts53 overlaps earlier prompts: {bad}")
    sel = jread(OUT / "select" / "selection.json")["selected"]
    mask, s = sel["mask"], sel["s"]
    sd, M, A = X.sd, X.M, X.A
    store = Store(OUT / "confirm" / "cases.json", dict(split="confirm", forced=bool(FORCE and not gate["run"]),
                                                        selected=sel, layer=LAYER, scenes={}))
    arms = [K.Arm("learned", "learned", s=s, mask=mask), K.Arm("random777", "random", s=s, mask=mask, seed=777)]
    eta = T.ARMS["g3"]
    for i, (cid, prompt, noun, seed) in enumerate(prompts53.cases()):
        od = OUT / "confirm" / cid
        sc = store.d["scenes"].get(cid)
        if sc is None:
            if L.left("confirm") <= 0:
                log("confirm budget reached; stopping")
                return "budget"
            y, _ = X.run(prompt, seed, K.Arm("none"), None)
            y = y.astype(np.float64)
            save(y, od / "final.png")
            R = Mx.regions(M, Mx.arr(y.astype(np.uint8)), noun)
            Mx.save_regions(od / "regions.npz", R)
            sc = dict(prompt=prompt, noun=noun, seed=seed, subj_area=R["subj_area"], bg_area=R["bg_area"],
                      eligible=bool(R["subj_area"] >= 0.005 and R["bg_area"] >= 0.02))
            if i == 0:
                y2, _ = T.sample(sd, A, prompt, seed, None, 0.0)
                sc["reference_vs_target51_mean_abs"] = float(np.abs(y2.astype(np.float64) - y).mean())
            store.d["scenes"][cid] = sc
            jwrite(store.path, store.d)
            L.tick()
        if not sc["eligible"]:
            continue
        y = load_png(od / "final.png")
        R = Mx.load_regions(od / "regions.npz")
        al = torch.from_numpy(Mx.feather(R["subject"])[..., 0]).float().to(DEV)
        if not run_scene_arms(X, L, "confirm", store, "confirm", cid, prompt, seed, y, R, al, arms, od):
            log("confirm budget reached; stopping")
            return "budget"
        tgt = T.target_of(np.ascontiguousarray(y.astype(np.uint8)), al)
        if not store.has(cid, "post"):
            t_u8 = tgt.permute(1, 2, 0).cpu().numpy()
            save(t_u8, od / "post.png")
            store.add(dict(split="confirm", case=cid, arm="post", **X.score(y, t_u8.astype(np.float64), R, al)))
        if not store.has(cid, "explicit"):
            if L.left("confirm") <= 0:
                return "budget"
            t0 = time.time()
            g, _ = T.sample(sd, A, prompt, seed, (tgt / 255)[None], eta)
            g = g.astype(np.float64)
            save(g, od / "explicit.png")
            store.add(dict(split="confirm", case=cid, arm="explicit", **X.score(y, g, R, al),
                           seconds=time.time() - t0))
            L.tick()
        log(f"confirm {i + 1}/24 {cid} done ({L.total():.2f} GPU-h)")
    cs = store.cases()
    summ = {a: K.summarize(cs, a) for a in ("learned", "random777", "explicit", "post")}
    pairs = [paired(cs, "learned", b) for b in ("random777", "explicit", "post")]
    elig = sum(v["eligible"] for v in store.d["scenes"].values())
    jwrite(OUT / "confirm" / "summary.json", dict(selected=sel, n_eligible=elig, summary=summ, paired=pairs,
                                                  forced=store.d["forced"]))
    log(f"confirm done: {elig} eligible scenes")


def self_inputs(X, L):
    """SELF=1: rebuild the inputs (selfdata53). Returns False to stop (budget or a failed gate)."""
    if "direction" in MODES:
        L.stage = "direction"
        r = SD53.train_direction(X.sd, C, N, narfm48, DATA, log)
        L.tick()
        if not r["ok"]:
            log("STOP: the retrained direction fails the round-50 recognition gate (see data/direction/direction.json)")
            raise SystemExit(GATE_EXIT)
    if "scenes" in MODES:
        L.stage = "scenes"
        for split, stop in (("train", SD53.N_CALIB), ("select", None), ("test", None)):
            if SD53.gen_scenes(X, Mx, DATA, split, sorted(prompts51.cases(split)), L, "scenes", log,
                               stop_after_eligible=stop) is None:
                return False
    if "thresholds" in MODES:
        L.stage = "thresholds"
        if SD53.thresholds(X, Pm, DATA, L, "thresholds", log) is None:
            return False
    return True


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L = N.Ledger()
    if SELF and "data" in MODES:                   # before any model is loaded (data48 loads its own depth model)
        L.stage = "data"
        SD53.build_camedit(DATA, log)
        L.tick()
        torch.cuda.empty_cache()
    X = Ctx()
    log(f"capstone {CAP}; outputs {OUT}; layer {LAYER}; self-contained {SELF}; modes {MODES}")
    if SELF and not self_inputs(X, L):
        log("STOPPED: a stage reached its GPU-hour cap; rerun to continue (see README, 'If the run stops early')")
        raise SystemExit(BUDGET_EXIT)
    if "smoke" in MODES and not (OUT / "smoke.json").exists():
        L.stage = "smoke"
        smoke(X, L)
    if "select" in MODES and not (OUT / "select" / "selection.json").exists():
        L.stage = "select"
        if do_select(X, L) is None:
            raise SystemExit(BUDGET_EXIT)
    if "test" in MODES and not (OUT / "test" / "gate.json").exists():
        L.stage = "test"
        if do_test(X, L) is None:
            raise SystemExit(BUDGET_EXIT)
    if "confirm" in MODES and not (OUT / "confirm" / "summary.json").exists() \
            and not (OUT / "confirm" / "skipped.json").exists():
        L.stage = "confirm"
        if do_confirm(X, L) == "budget":
            raise SystemExit(BUDGET_EXIT)
    L.tick()
    log(f"done; {L.total():.2f} GPU-h in total")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(1)
