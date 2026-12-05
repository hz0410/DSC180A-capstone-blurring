"""Round 53 report (CPU): tables, paired tests and figures from the driver's JSON outputs. Never reruns a model.

usage:  python narfm53/report53.py <outputs/steer53 directory> [<report directory, default <outputs>/report>]
Writes report.md, fig_select.png, fig_test.png and (if run) fig_confirm.png. Safe to run after any stage.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core53 as K  # noqa: E402


def jread(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def fmt(v, nd=2):
    return "–" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def arm_table(cases, arms, title):
    L = [f"### {title}", "",
         "| arm | n | success (Wilson 95%) | on target | subject OK | background OK | unmeasurable | median r (px) "
         "| median \\|r−3\\| | median edit / ‖x0‖ |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for a in arms:
        cs = [c for c in cases if c["arm"] == a]
        if not cs:
            continue
        s = K.summarize(cases, a)
        lo, hi = K.wilson(s["success"], s["n"])
        rel = sorted(c["x0_rel_med"] for c in cs if c.get("x0_rel_med") is not None)
        mrel = rel[len(rel) // 2] if rel else None
        L.append(f"| {a} | {s['n']} | {s['success']}/{s['n']} ({lo:.0%}–{hi:.0%}) | {s['on_target']} | "
                 f"{s['subject_ok']} | {s['bg_ok']} | {s['unmeasurable']} | {fmt(s['r_median'])} | "
                 f"{fmt(s['abs_err_median'])} | {fmt(mrel, 3)} |")
    return L + [""]


def pair_table(pairs):
    L = ["| comparison | scenes | A only | B only | exact McNemar p |", "|---|---|---|---|---|"]
    for p in pairs:
        L.append(f"| {p['a']} vs {p['b']} | {p['n']} | {p['a_only']} | {p['b_only']} | {p['p_exact']:.3f} |")
    return L + [""]


def paired(cases, a, b):
    sa = {c["case"]: c["success"] for c in cases if c["arm"] == a}
    sb = {c["case"]: c["success"] for c in cases if c["arm"] == b}
    common = sorted(set(sa) & set(sb))
    n10 = sum(sa[c] and not sb[c] for c in common)
    n01 = sum(sb[c] and not sa[c] for c in common)
    return dict(a=a, b=b, n=len(common), a_only=n10, b_only=n01, p_exact=K.mcnemar_exact(n10, n01))


def fig_select(cases, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for mask, mk in (("all", "o"), ("bg", "s")):
        xs, med, lo, hi, succ = [], [], [], [], []
        for s in K.S_GRID:
            rs = sorted(c["r"] for c in cases if c["arm"] == f"learned_{mask}_s{s:g}" and c["r"] == c["r"])
            if not rs:
                continue
            xs.append(s)
            med.append(rs[len(rs) // 2])
            lo.append(rs[len(rs) // 4])
            hi.append(rs[(3 * len(rs)) // 4])
            succ.append(K.summarize(cases, f"learned_{mask}_s{s:g}")["success"])
        if xs:
            ax[0].errorbar(xs, med, yerr=[[max(m - l, 0.0) for m, l in zip(med, lo)],
                                          [max(h - m, 0.0) for m, h in zip(med, hi)]],
                           marker=mk, capsize=3, label=f"mask {mask}")
            ax[1].plot(xs, succ, marker=mk, label=f"mask {mask}")
    ax[0].axhspan(K.T_BLUR - K.TOL, K.T_BLUR + K.TOL, color="0.85", label="on-target band")
    for a in ax:
        a.set_xscale("log")
        a.set_xlabel("amplification s (log)")
        a.legend()
    ax[0].set_ylabel("delivered background blur r (px), median and IQR")
    ax[1].set_ylabel("successes (of select scenes)")
    ax[0].set_title("Select split: delivered blur vs edit strength")
    ax[1].set_title("Select split: successes vs edit strength")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_arms(cases, arms, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arms = [a for a in arms if any(c["arm"] == a for c in cases)]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for i, a in enumerate(arms):
        s = K.summarize(cases, a)
        lo, hi = K.wilson(s["success"], s["n"])
        p = s["success"] / s["n"] if s["n"] else 0
        ax[0].bar(i, p, color="0.6")
        ax[0].errorbar(i, p, yerr=[[max(p - lo, 0.0)], [max(hi - p, 0.0)]], color="k", capsize=4)
        rs = [c["r"] for c in cases if c["arm"] == a and c["r"] == c["r"]]
        ax[1].scatter([i] * len(rs), rs, s=14, alpha=0.7)
    ax[1].axhspan(K.T_BLUR - K.TOL, K.T_BLUR + K.TOL, color="0.88")
    for a_ in ax:
        a_.set_xticks(range(len(arms)))
        a_.set_xticklabels(arms, rotation=30, ha="right")
    ax[0].set_ylabel("success rate (Wilson 95%)")
    ax[0].set_ylim(0, 1)
    ax[1].set_ylabel("delivered background blur r (px), one dot per scene")
    ax[0].set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(out, rep):
    out, rep = Path(out), Path(rep)
    rep.mkdir(parents=True, exist_ok=True)
    L = ["# Round 53 report: NA-RFM with TFG's update form", ""]
    dj = jread(out / "data" / "direction" / "direction.json")
    pj = jread(out / "data" / "pres" / "pres.json")
    if dj or pj:
        L += ["## Self-contained inputs (rebuilt in this run)", ""]
        if dj:
            L.append(f"- encoder direction retrained on CamEdit pairs {dj['n']}: val AUC {dj['upstream_val_auc']:.3f}, "
                     f"test AUC {dj['test_auc_raw']:.3f}, paired accuracy {dj['test_pacc']:.3f} "
                     f"({'passes' if dj['ok'] else 'FAILS'} the round-50 gate)")
        if pj and "thresholds" in pj:
            th = pj["thresholds"]
            L.append("- preservation thresholds (round 51 G1 rule, recomputed): " + ", ".join(
                f"{k} ≥ {v['lo']:.3f}" + (f" and ≤ {v['hi']:.3f}" if "hi" in v else "") for k, v in th.items()))
            sp = pj.get("sanity_P1_detected")
            if sp:
                L.append(f"- sanity: subject softening detected in {sp['detected']}/{sp['n']} cases")
        L.append("")
    sm = jread(out / "smoke.json") or jread(out / "smoke_failed.json")
    if sm:
        L += ["## Smoke checks", "", f"- passed: **{sm['ok']}**; reference reproduced (mean |Δ|): "
              f"{sm['checks']['none_vs_stored_mean_abs']:.3f}",
              "- one-step propagation of an x0 edit (measured vs analytic):"]
        for p in sm["propagation"]:
            L.append(f"  - step {p['k']}, {p['update']}: {p['coef']:.3f} vs {p['analytic']:.3f}")
        L += ["- learned edit size at s = 1 (‖edit‖/‖x0‖): " +
              ", ".join(f"step {s['k']}: {s['learned_rel_s1']:.4f}" for s in sm["scale"]), ""]
    sel = jread(out / "select" / "selection.json")
    sc = jread(out / "select" / "cases.json")
    if sc:
        cs = sc["cases"]
        L += ["## Select split (configuration choice; development data)", ""]
        arms = ["none"] + [f"learned_{m}_s{s:g}" for m in K.MASKS for s in K.S_GRID]
        L += arm_table(cs, arms, f"{len(sc['scenes'])} eligible scenes")
        if sel:
            L += [f"**Selected:** mask `{sel['selected']['mask']}`, s = {sel['selected']['s']:g} "
                  f"(rule: {sel['rule']}).", ""]
        fig_select(cs, rep / "fig_select.png")
        L += ["![select](fig_select.png)", ""]
    tc = jread(out / "test" / "cases.json")
    if tc:
        cs = tc["cases"]
        arms = ["none", "learned"] + [f"random{s}" for s in K.RAND_SEEDS] + ["learned_recompute", "explicit_f2",
                                                                           "explicit", "post"]
        L += ["## Test split (selected configuration; scenes reused from round 51)", ""]
        L += arm_table(cs, arms, f"{len(tc['scenes'])} eligible scenes")
        pairs = [paired(cs, "learned", f"random{s}") for s in K.RAND_SEEDS]
        pairs += [paired(cs, "learned", b) for b in ("learned_recompute", "explicit_f2", "explicit", "post")]
        pairs = [p for p in pairs if p["n"] > 0]
        L += ["### Paired comparisons (success)", ""] + pair_table(pairs)
        g = jread(out / "test" / "gate.json")
        if g:
            L += [f"**Confirmation gate:** {'passed' if g['run'] else 'not passed'} — learned {g['learned_success']}"
                  f"/{g['n']}, best random {g['best_random_success']}/{g['n']} (rule: {g['rule']}).", ""]
        fig_arms(cs, arms, rep / "fig_test.png", "Test split")
        L += ["![test](fig_test.png)", ""]
    cc = jread(out / "confirm" / "cases.json")
    sk = jread(out / "confirm" / "skipped.json")
    if sk:
        L += ["## Fresh-scene confirmation", "", "Not run: the frozen gate did not pass (bounded negative).", ""]
    elif cc:
        cs = cc["cases"]
        elig = [k for k, v in cc["scenes"].items() if v.get("eligible")]
        L += ["## Fresh-scene confirmation (24 new prompts; run once)", "",
              f"Eligible scenes: {len(elig)} of {len(cc['scenes'])}." + (" **Forced past the gate.**"
                                                                         if cc.get("forced") else ""), ""]
        arms = ["learned", "random777", "explicit", "post"]
        L += arm_table(cs, arms, "confirmation")
        L += ["### Paired comparisons (success)", ""] + pair_table([paired(cs, "learned", b)
                                                                    for b in ("random777", "explicit", "post")])
        fig_arms(cs, arms, rep / "fig_confirm.png", "Fresh-scene confirmation")
        L += ["![confirm](fig_confirm.png)", ""]
    L += ["## Reading guide", "",
          "- success = delivered blur within 3 ± 1.33 px **and** subject preserved **and** background structure kept "
          "(round 51 G1 criterion, frozen thresholds); unmeasurable counts as failure.",
          "- `learned` vs `random*`: random edits are rescaled at every step to the learned edit's size, so a "
          "difference means blur specificity, not edit size.",
          "- `learned` vs `learned_recompute`: the same edit carried with the old update; the difference is the effect "
          "of the update form.",
          "- `explicit_f2` (round 51's stored F2 images) / `explicit` (run here, F3 configuration) and `post` are the "
          "explicit-target guidance and post-processing references.", ""]
    (rep / "report.md").write_text("\n".join(L))
    print(f"wrote {rep / 'report.md'}")


if __name__ == "__main__":
    o = sys.argv[1] if len(sys.argv) > 1 else "outputs/steer53"
    main(o, sys.argv[2] if len(sys.argv) > 2 else str(Path(o) / "report"))
