"""Round 53 core: sampler, activation edit, update forms and decision rules.

Kept free of the capstone imports so it can be unit-tested on CPU with a fake Stable Diffusion object
(tests/test_core53.py). steer53.py checks on the GPU that `step` here equals steer51/target51.step.

Sampler arithmetic = steer51/target51.sample with eta 0 (SD 1.5, DDIM 50, CFG 7.5, fp16 latents between steps), plus
the NA-RFM activation edit of night50.Steer:
    term = s * (x0_hooked - x0_clean),   both from batch-1 conditional calls, hook h <- h + w |h| d/|d|
inside WINDOW, applied to x0, and then one of two DDIM update forms:
    recompute  eps' = (z - sqrt(a) x0_new) / sqrt(1 - a); z_prev = DDIM(z, eps')       (rounds 48-50, NA-RFM upstream)
    tfg        z_prev = DDIM(z, eps) + sqrt(abar_prev) * (x0_new - x0)                    (TFG upstream, round 51 F2)
"""
import math

import torch

WINDOW = list(range(34, 45))          # edited steps 34-44; 45-49 unedited (= F2 / F3 explicit-target window)
W_FEAT = 0.7                          # NA-RFM feature strength (paper value, used in rounds 48-51)
S_GRID = [1.0, 3.0, 9.0, 27.0]        # x0-space amplification grid (select split only)
MASKS = ["all", "bg"]                 # edit everywhere, or only where the background mask is on
RAND_SEEDS = [777, 778, 779]          # random directions for the matched controls (same seeds as rounds 49-51)
T_BLUR = 3.0
TOL = max(1.33, 0.2 * T_BLUR)


def a_prev(sd, k):
    """abar at the DDIM step's previous timestep, as diffusers' DDIMScheduler.step chooses it (= target51.a_prev)."""
    t = int(sd.ts[k])
    pt = t - sd.sched.config.num_train_timesteps // sd.sched.num_inference_steps
    return float(sd.sched.alphas_cumprod[pt]) if pt >= 0 else float(sd.sched.final_alpha_cumprod)


def step(sd, k, t, zf, e, x0, x0_new, update):
    """One DDIM (eta 0) step; identical arithmetic to target51.step."""
    a = sd.alpha_at(k)
    if update == "recompute":
        e2 = (zf - a ** 0.5 * x0_new) / (1 - a) ** 0.5
        return sd.sched.step(e2, t, zf).prev_sample
    if update != "tfg":
        raise ValueError(update)
    e0 = (zf - a ** 0.5 * x0) / (1 - a) ** 0.5
    base = sd.sched.step(e0, t, zf).prev_sample
    return base + a_prev(sd, k) ** 0.5 * (x0_new - x0)


def analytic_coef(sd, k, update):
    """Fraction of an x0 edit that reaches z_prev in one step (target51.propagation_checks)."""
    ap, a = a_prev(sd, k), sd.alpha_at(k)
    if update == "recompute":
        return ap ** 0.5 - a ** 0.5 * ((1 - ap) / (1 - a)) ** 0.5
    return ap ** 0.5


def unit(v):
    v = v.float().flatten()
    return v / (v.norm() + 1e-12)


class Arm:
    """kind: none | learned | random.  For random, the edit is rescaled at every step to the norm of the learned
    edit computed at the same latent (matched x0-space output change, the round 50/51 lesson)."""

    def __init__(self, name, kind="none", s=0.0, mask="all", update="tfg", seed=None, w=W_FEAT):
        assert kind in ("none", "learned", "random") and mask in MASKS and update in ("tfg", "recompute")
        self.name, self.kind, self.s, self.mask, self.update, self.seed, self.w = name, kind, s, mask, update, seed, w

    def cfg(self):
        return dict(name=self.name, kind=self.kind, s=self.s, mask=self.mask, update=self.update, seed=self.seed,
                    w=self.w)

    @property
    def active(self):
        return self.kind != "none" and self.s > 0


def edit_terms(sd, z, t, emb, a, layer, dirs, w):
    """{name: x0_hooked - x0_clean} for each direction in dirs (one clean call shared). Batch-1 conditional calls,
    as night50.Steer._act."""
    zf = z.float()
    h = sd.hook(layer)
    ec = sd.eps(z, t, emb).float()
    x0c = (zf - (1 - a) ** 0.5 * ec) / a ** 0.5
    out = {}
    for name, d in dirs.items():
        h.d, h.w, h.rows = d, w, (0, 1)
        try:
            eh = sd.eps(z, t, emb).float()
        finally:
            h.d, h.rows = None, None
        out[name] = (zf - (1 - a) ** 0.5 * eh) / a ** 0.5 - x0c
    return out


@torch.no_grad()
def sample(sd, prompt, seed, arm, layer=None, d_learned=None, d_random=None, m_bg=None, window=WINDOW, cfg=7.5):
    """Returns (uint8 image, info). arm.kind == 'none' reproduces target51.sample(eta 0) bit for bit.
    m_bg: (1,1,64,64) soft background mask in [0,1], required when arm.mask == 'bg'."""
    uncond, cond = sd.embed([""]), sd.embed([prompt])
    z = sd.init_latent(seed)
    info = dict(steps=[], x0_rel=[], learned_rel=[], rescale=[])
    for k, t in enumerate(sd.ts):
        out = sd.eps(torch.cat([z, z]), t, torch.cat([uncond, cond]))
        eu, ec = out[:1].float(), out[1:2].float()
        e = eu + cfg * (ec - eu)
        a = sd.alpha_at(k)
        zf = z.float()
        x0 = (zf - (1 - a) ** 0.5 * e) / a ** 0.5
        x0_new = x0
        if arm.active and k in window:
            dirs = {"learned": d_learned}
            if arm.kind == "random":
                dirs["random"] = d_random
            raw = edit_terms(sd, z, t, cond, a, layer, dirs, arm.w)
            if arm.mask == "bg":
                raw = {n: v * m_bg for n, v in raw.items()}
            term = raw["learned"]
            if arm.kind == "random":
                r = raw["random"]
                f = float(term.norm() / (r.norm() + 1e-20))
                term = r * f
                info["rescale"].append(f)
            term = arm.s * term
            x0n = float(x0.norm()) + 1e-12
            info["steps"].append(k)
            info["x0_rel"].append(float(term.norm()) / x0n)
            info["learned_rel"].append(arm.s * float(raw["learned"].norm()) / x0n)
            x0_new = x0 + term
        z = step(sd, k, t, zf, e, x0, x0_new, arm.update).to(sd.dt)
    return sd.to_uint8(z), info


def bg_mask64(al):
    """Soft background weight at latent resolution: 1 - feathered subject mask mean-pooled 8x8 (anchor52.m64_of)."""
    return 1 - torch.nn.functional.avg_pool2d(al[None, None].float(), 8)


# ---------------------------------------------------------------- statistics and frozen decision rules
def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (min(p, max(0.0, c - h)), max(p, min(1.0, c + h)))     # guard round-off at p = 0 or 1


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from discordant counts b (A only) and c (B only)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def summarize(cases, arm):
    """cases: list of dicts with keys arm, success, on_target, subject_ok, bg_ok, r. Returns per-arm summary."""
    cs = [c for c in cases if c["arm"] == arm]
    rs = [c["r"] for c in cs if c["r"] == c["r"]]
    rs.sort()
    med = lambda v: (v[len(v) // 2] if len(v) % 2 else 0.5 * (v[len(v) // 2 - 1] + v[len(v) // 2])) if v else None
    err = sorted(abs(r - T_BLUR) for r in rs)
    return dict(n=len(cs), success=sum(c["success"] for c in cs), on_target=sum(c["on_target"] for c in cs),
                subject_ok=sum(c["subject_ok"] for c in cs), bg_ok=sum(c["bg_ok"] for c in cs),
                unmeasurable=sum(c["r"] != c["r"] for c in cs), r_median=med(rs), abs_err_median=med(err))


def select_config(summ):
    """Frozen selection rule (README): among learned configurations, maximum select-split successes; ties -> smaller
    median |r - 3| (unmeasurable-only configurations rank last); then smaller s; then mask 'bg' before 'all'.
    summ: {(mask, s): summarize(...)}. Returns the chosen (mask, s)."""
    def key(ms):
        v = summ[ms]
        e = v["abs_err_median"] if v["abs_err_median"] is not None else 1e9
        return (-v["success"], e, ms[1], 0 if ms[0] == "bg" else 1)
    return sorted(summ, key=key)[0]


def confirm_gate(test_summ, n_eligible):
    """Frozen gate for the fresh-scene confirmation (README): run it if the learned arm succeeds on >= 2 test scenes,
    or beats the best matched random arm by >= 2 scenes. Otherwise the result is a bounded negative and the GPU time
    is not spent."""
    lk = test_summ["learned"]["success"]
    rk = max(test_summ[a]["success"] for a in test_summ if a.startswith("random"))
    run = lk >= 2 or (lk - rk) >= 2
    return dict(run=bool(run), learned_success=lk, best_random_success=rk, n=n_eligible,
                rule="learned >= 2/n or learned - best random >= 2")
