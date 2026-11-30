"""CPU tests for round 53 (no GPU, no Stable Diffusion): a fake SD with a real DDIM schedule and a hookable feature
checks the sampler arithmetic, the two update forms, the matched-random rescaling, masking and the decision rules.
Run:  python -m pytest -q tests        (set CAPSTONE=<q2-steer50 checkout> to include the prompt-overlap test)
"""
import json
import math
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "narfm53"))
import core53 as K  # noqa: E402
import prompts53  # noqa: E402
import report53  # noqa: E402


# ---------------------------------------------------------------- fake SD
class FakeSched:
    def __init__(self, n=50, T=1000):
        betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, T, dtype=torch.float64) ** 2
        self.alphas_cumprod = torch.cumprod(1 - betas, 0)
        self.final_alpha_cumprod = torch.tensor(1.0, dtype=torch.float64)
        self.config = types.SimpleNamespace(num_train_timesteps=T)
        self.num_inference_steps = n
        self.timesteps = torch.arange(0, n).flip(0) * (T // n) + 1

    def step(self, e, t, z):
        t = int(t)
        pt = t - 1000 // self.num_inference_steps
        a = float(self.alphas_cumprod[t])
        ap = float(self.alphas_cumprod[pt]) if pt >= 0 else float(self.final_alpha_cumprod)
        x0 = (z - (1 - a) ** 0.5 * e) / a ** 0.5
        return types.SimpleNamespace(prev_sample=ap ** 0.5 * x0 + (1 - ap) ** 0.5 * e)


class FakeHook:
    def __init__(self):
        self.d, self.w, self.rows = None, 0.0, None


class FakeSD:
    """eps(z) = tanh(A h + b(emb)), h = B z (the hooked feature), edited like SteerHook: h + w |h| d / |d|."""

    def __init__(self):
        g = torch.Generator().manual_seed(0)
        self.A = torch.randn(4 * 8 * 8, 4 * 8 * 8, generator=g) / 16
        self.B = torch.randn(4 * 8 * 8, 4 * 8 * 8, generator=g) / 16
        self.sched = FakeSched()
        self.ts = list(self.sched.timesteps)
        self.dt = torch.float32
        self._hook = FakeHook()

    def hook(self, key):
        return self._hook

    def alpha_at(self, k):
        return float(self.sched.alphas_cumprod[int(self.ts[k])])

    def embed(self, texts):
        return torch.tensor([[float(len(texts[0]) % 7) / 7]])

    def init_latent(self, seed):
        return torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(seed))

    def eps(self, z, t, emb):
        out = []
        for i in range(z.shape[0]):
            h = self.B @ z[i].flatten().float()
            hk = self._hook
            if hk.d is not None and hk.rows is not None and hk.rows[0] <= i < hk.rows[1]:
                h = h + hk.w * h.norm() * hk.d / (hk.d.norm() + 1e-8)
            out.append(torch.tanh(self.A @ h + float(emb[i % emb.shape[0], 0]) + float(t) / 1000).view(1, 4, 8, 8))
        return torch.cat(out)

    def to_uint8(self, z):
        x = torch.sigmoid(z[0, :3]).permute(1, 2, 0)
        return (x * 255).round().byte().numpy()


def reference_loop(sd, prompt, seed):
    """target51.sample(eta 0) arithmetic written out independently."""
    uncond, cond = sd.embed([""]), sd.embed([prompt])
    z = sd.init_latent(seed)
    for k, t in enumerate(sd.ts):
        out = sd.eps(torch.cat([z, z]), t, torch.cat([uncond, cond]))
        eu, ec = out[:1].float(), out[1:2].float()
        e = eu + 7.5 * (ec - eu)
        a = sd.alpha_at(k)
        zf = z.float()
        x0 = (zf - (1 - a) ** 0.5 * e) / a ** 0.5
        e0 = (zf - a ** 0.5 * x0) / (1 - a) ** 0.5
        z = sd.sched.step(e0, t, zf).prev_sample.to(sd.dt)
    return sd.to_uint8(z), z


D = K.unit(torch.randn(256, generator=torch.Generator().manual_seed(1)))
R = K.unit(torch.randn(256, generator=torch.Generator().manual_seed(2)))


def run(sd, arm, **kw):
    return K.sample(sd, "a fox", 3, arm, layer="enc", d_learned=D, d_random=R, **kw)


# ---------------------------------------------------------------- sampler
def test_none_reproduces_reference_bitwise():
    sd = FakeSD()
    ref, _ = reference_loop(sd, "a fox", 3)
    out, info = run(sd, K.Arm("none"))
    assert np.array_equal(out, ref) and info["steps"] == []


def test_learned_edits_only_inside_window_and_changes_output():
    sd = FakeSD()
    ref, _ = reference_loop(sd, "a fox", 3)
    out, info = run(sd, K.Arm("l", "learned", s=3.0))
    assert info["steps"] == K.WINDOW
    assert not np.array_equal(out, ref)
    out0, info0 = run(sd, K.Arm("l", "learned", s=3.0), window=[])
    assert np.array_equal(out0, ref) and info0["steps"] == []


def test_zero_feature_strength_gives_zero_edit():
    sd = FakeSD()
    z = sd.init_latent(3)
    t = sd.ts[34]
    terms = K.edit_terms(sd, z, t, sd.embed(["x"]), sd.alpha_at(34), "enc", {"learned": D}, 0.0)
    assert float(terms["learned"].abs().max()) == 0.0
    assert sd._hook.d is None and sd._hook.rows is None          # hook disarmed after use


@pytest.mark.parametrize("update", ["tfg", "recompute"])
def test_one_step_propagation_matches_analytic(update):
    sd = FakeSD()
    k = 39
    t = sd.ts[k]
    zf = torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(5))
    e = sd.eps(zf, t, sd.embed(["x"])).float()
    a = sd.alpha_at(k)
    x0 = (zf - (1 - a) ** 0.5 * e) / a ** 0.5
    delta = torch.randn(x0.shape, generator=torch.Generator().manual_seed(6)) * 1e-2
    dz = K.step(sd, k, t, zf, e, x0, x0 + delta, update) - K.step(sd, k, t, zf, e, x0, x0, update)
    coef = float((dz * delta).sum() / (delta * delta).sum())
    assert abs(coef - K.analytic_coef(sd, k, update)) < 1e-4
    if update == "tfg":
        assert K.analytic_coef(sd, k, "tfg") > 5 * K.analytic_coef(sd, k, "recompute")   # the round 51 finding


def test_tfg_base_step_is_plain_ddim():
    sd = FakeSD()
    k, t = 20, sd.ts[20]
    zf = torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(7))
    e = sd.eps(zf, t, sd.embed(["x"])).float()
    a = sd.alpha_at(k)
    x0 = (zf - (1 - a) ** 0.5 * e) / a ** 0.5
    assert torch.allclose(K.step(sd, k, t, zf, e, x0, x0, "tfg"), sd.sched.step(e, t, zf).prev_sample, atol=1e-5)


def test_random_is_matched_to_learned_edit_size_every_step():
    sd = FakeSD()
    _, info = run(sd, K.Arm("r", "random", s=3.0, seed=777))
    assert len(info["x0_rel"]) == len(K.WINDOW)
    for a, b in zip(info["x0_rel"], info["learned_rel"]):
        assert abs(a - b) <= 1e-5 * max(b, 1e-12)
    out_l, _ = run(sd, K.Arm("l", "learned", s=3.0))
    out_r, _ = run(sd, K.Arm("r", "random", s=3.0, seed=777))
    assert not np.array_equal(out_l, out_r)


def test_background_mask_zero_means_no_edit():
    sd = FakeSD()
    ref, _ = reference_loop(sd, "a fox", 3)
    out, info = run(sd, K.Arm("l", "learned", s=9.0, mask="bg"), m_bg=torch.zeros(1, 1, 8, 8))
    assert np.array_equal(out, ref) and max(info["x0_rel"]) == 0.0
    out1, _ = run(sd, K.Arm("l", "learned", s=9.0, mask="bg"), m_bg=torch.ones(1, 1, 8, 8))
    out2, _ = run(sd, K.Arm("l", "learned", s=9.0, mask="all"))
    assert np.array_equal(out1, out2)


def test_bg_mask64_shape_and_range():
    al = torch.zeros(512, 512)
    al[200:300, 200:300] = 1
    m = K.bg_mask64(al)
    assert m.shape == (1, 1, 64, 64) and float(m.min()) == 0.0 and float(m.max()) == 1.0


# ---------------------------------------------------------------- statistics and rules
def test_wilson_matches_round51_numbers():
    lo, hi = K.wilson(20, 32)
    assert (round(lo, 2), round(hi, 2)) == (0.45, 0.77)            # F3: "20/32 (Wilson 45-77%)"
    lo, hi = K.wilson(3, 21)
    assert (round(lo, 2), round(hi, 2)) == (0.05, 0.35)            # G2 A1: 3/21 (5-35%)


def test_mcnemar_exact_matches_round51_numbers():
    assert abs(K.mcnemar_exact(0, 7) - 0.0156) < 1e-3              # G2: A1 vs A0 0-7, p 0.016
    assert abs(K.mcnemar_exact(0, 12) - 0.00049) < 1e-4            # 0-12, p 0.0005
    assert K.mcnemar_exact(0, 0) == 1.0


def mk(arm, success, r, case="c"):
    return dict(arm=arm, case=case, success=success, on_target=abs(r - 3) <= 1.33 if r == r else False,
                subject_ok=True, bg_ok=True, r=r)


def test_summarize_counts_unmeasurable_as_failure():
    cs = [mk("a", True, 3.0, "1"), mk("a", False, float("nan"), "2"), mk("a", False, 1.0, "3")]
    s = K.summarize(cs, "a")
    assert s["n"] == 3 and s["success"] == 1 and s["unmeasurable"] == 1 and s["r_median"] == 2.0


def test_select_config_rule():
    base = dict(n=10, on_target=0, subject_ok=0, bg_ok=0, unmeasurable=0, r_median=1.0)
    summ = {("all", 1.0): dict(base, success=2, abs_err_median=1.0),
            ("bg", 9.0): dict(base, success=2, abs_err_median=0.5),
            ("bg", 3.0): dict(base, success=1, abs_err_median=0.1)}
    assert K.select_config(summ) == ("bg", 9.0)                     # most successes, then smaller |r-3|
    summ = {("all", 3.0): dict(base, success=0, abs_err_median=None),
            ("bg", 27.0): dict(base, success=0, abs_err_median=2.0)}
    assert K.select_config(summ) == ("bg", 27.0)                    # unmeasurable-only ranks last
    summ = {("all", 3.0): dict(base, success=1, abs_err_median=0.5),
            ("bg", 3.0): dict(base, success=1, abs_err_median=0.5),
            ("bg", 1.0): dict(base, success=1, abs_err_median=0.5)}
    assert K.select_config(summ) == ("bg", 1.0)                     # then smaller s, then bg


def test_confirm_gate():
    s = lambda k: dict(success=k)
    assert K.confirm_gate(dict(learned=s(2), random777=s(2), random778=s(0)), 11)["run"]
    assert not K.confirm_gate(dict(learned=s(1), random777=s(0)), 11)["run"]
    assert not K.confirm_gate(dict(learned=s(0), random777=s(0)), 11)["run"]


# ---------------------------------------------------------------- prompts
def test_prompts53_cases():
    cs = prompts53.cases()
    assert len(cs) == 24 and cs[0][0] == "n01" and cs[-1][3] == 724
    assert len({c[2] for c in cs}) == 24 and all(c[1].endswith(prompts53.SUFFIX) for c in cs)


@pytest.mark.skipif(not os.environ.get("CAPSTONE"), reason="set CAPSTONE to a q2-steer50 checkout")
def test_prompts53_no_overlap_with_earlier_rounds():
    cap = Path(os.environ["CAPSTONE"])
    sys.path[:0] = [str(cap / "steering" / "pareto48"), str(cap / "steering" / "steer51")]
    import prompts48
    import prompts51
    assert prompts53.overlap_check(prompts48, prompts51) == []


# ---------------------------------------------------------------- report on synthetic outputs
def test_report_runs_on_synthetic_outputs(tmp_path):
    rng = np.random.default_rng(0)

    def case(split, cid, arm, r, ok):
        return dict(split=split, case=cid, arm=arm, r=r, on_target=abs(r - 3) <= 1.33, subject_ok=ok, bg_ok=True,
                    success=bool(abs(r - 3) <= 1.33 and ok), x0_rel_med=0.01)
    sel_cases = []
    for i in range(10):
        sel_cases.append(case("select", f"s{i:02d}", "none", 0.0, True))
        for m in K.MASKS:
            for s in K.S_GRID:
                sel_cases.append(case("select", f"s{i:02d}", f"learned_{m}_s{s:g}", float(rng.uniform(0, s / 3)),
                                      bool(rng.random() > 0.3)))
    (tmp_path / "select").mkdir()
    (tmp_path / "select" / "cases.json").write_text(json.dumps(dict(scenes=[f"s{i:02d}" for i in range(10)],
                                                                    cases=sel_cases)))
    (tmp_path / "select" / "selection.json").write_text(json.dumps(dict(selected=dict(mask="bg", s=9.0), rule="r")))
    test_cases = []
    for i in range(11):
        for a in ["none", "learned", "random777", "random778", "random779", "learned_recompute", "post",
                  "explicit_f2"]:
            test_cases.append(case("test", f"x{i:02d}", a, float(rng.uniform(0, 4)), bool(rng.random() > 0.3)))
    (tmp_path / "test").mkdir()
    (tmp_path / "test" / "cases.json").write_text(json.dumps(dict(scenes=[f"x{i:02d}" for i in range(11)],
                                                                  cases=test_cases)))
    (tmp_path / "test" / "gate.json").write_text(json.dumps(dict(run=False, learned_success=1, best_random_success=1,
                                                                 n=11, rule="r")))
    (tmp_path / "confirm").mkdir()
    (tmp_path / "confirm" / "skipped.json").write_text(json.dumps(dict(reason="gate")))
    report53.main(tmp_path, tmp_path / "report")
    txt = (tmp_path / "report" / "report.md").read_text()
    assert "Select split" in txt and "Test split" in txt and "Not run" in txt
    assert (tmp_path / "report" / "fig_select.png").exists() and (tmp_path / "report" / "fig_test.png").exists()
    assert math.isfinite(0.0)


# ---------------------------------------------------------------- self-contained mode (selfdata53) with fakes
import selfdata53 as SD53  # noqa: E402


class FakeLedger:
    def __init__(self, budget=1e9):
        self.budget = budget

    def left(self, stage):
        return self.budget

    def tick(self):
        self.budget -= 1


def test_gen_scenes_stops_after_n_eligible_and_resumes(tmp_path):
    sizes = {"t01a": 0.1, "t01b": 0.001, "t02a": 0.2, "t02b": 0.3, "t03a": 0.4}        # t01b ineligible

    class FakeMx:
        @staticmethod
        def regions(M, img, noun):
            return dict(subj_area=sizes[noun], bg_area=0.5, tiles=[1, 2, 3])

        @staticmethod
        def arr(a):
            return a

        @staticmethod
        def save_regions(p, R):
            Path(p).write_text(json.dumps(R))

    class FakeX:
        M = None
        calls = 0

        def run(self, prompt, seed, arm, al):
            FakeX.calls += 1
            assert arm.kind == "none"
            return np.zeros((8, 8, 3), np.uint8), {}

    cases = [(c, "p", c, i) for i, c in enumerate(sorted(sizes))]
    man = SD53.gen_scenes(FakeX(), FakeMx, tmp_path, "train", cases, FakeLedger(), "scenes", print,
                          stop_after_eligible=3)
    assert sorted(man["scenes"]) == ["t01a", "t01b", "t02a", "t02b"]                    # stops once 3 are eligible
    assert sum(v["eligible"] for v in man["scenes"].values()) == 3
    n = FakeX.calls
    SD53.gen_scenes(FakeX(), FakeMx, tmp_path, "train", cases, FakeLedger(), "scenes", print, stop_after_eligible=3)
    assert FakeX.calls == n                                                             # resumed: nothing regenerated
    assert SD53.gen_scenes(FakeX(), FakeMx, tmp_path, "select", cases, FakeLedger(0), "scenes", print) is None


def test_thresholds_follow_pres52_rule(tmp_path, monkeypatch):
    from PIL import Image
    rng = np.random.default_rng(1)
    man = {}
    for i in range(40):                       # 35 eligible (every 7th excluded) -> calibration uses the first 31
        cid = f"t{i:02d}a"
        d = tmp_path / "train" / "scenes" / cid
        d.mkdir(parents=True)
        Image.fromarray(np.zeros((16, 16, 3), np.uint8)).save(d / "final.png")
        man[cid] = dict(eligible=(i % 7 != 3))
    (tmp_path / "train" / "manifest.json").write_text(json.dumps(dict(scenes=man)))
    scores = {}

    class FakeP:
        def score(self, y, x, R, al):
            v = dict(int_dino=float(rng.uniform(0.8, 1)), int_hf=float(rng.normal(0, 0.05)),
                     int_ssim=float(rng.uniform(0.7, 1)), bg_struct=float(rng.uniform(0.8, 1)))
            scores.setdefault("all", []).append(v)
            return v

    class FakeMx:
        @staticmethod
        def load_regions(p):
            s = np.zeros((16, 16), bool)
            s[4:12, 4:12] = True
            return dict(subject=s)

        @staticmethod
        def feather(s):
            return s.astype(np.float32)[..., None]

    class FakeX:
        P, A, Mx = FakeP(), None, FakeMx

    class FakePm:
        post = staticmethod(lambda P, y, al, r: y + r)
        jpeg = staticmethod(lambda a: a)
        vae_rt = staticmethod(lambda A, a: a)

    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    th = SD53.thresholds(FakeX(), FakePm, tmp_path, FakeLedger(), "thresholds", print)
    res = json.loads((tmp_path / "pres" / "pres.json").read_text())
    elig = sorted(c for c, v in man.items() if v["eligible"])
    assert res["calib"] == elig[:31]
    cal = [c for c in res["cases"] if c["kind"][0] == "N"]
    assert len(cal) == 31 * 7 and len([c for c in res["cases"] if c["kind"].startswith("P1")]) == 62
    for m in ("int_dino", "int_hf", "int_ssim", "bg_struct"):
        assert th[m]["lo"] == pytest.approx(np.percentile([c[m] for c in cal], 1))
    assert th["int_hf"]["hi"] == pytest.approx(np.percentile([c["int_hf"] for c in cal], 99))
    assert SD53.thresholds(FakeX(), FakePm, tmp_path, FakeLedger(), "thresholds", print) == th   # frozen once written
