"""Round 53 analysis figures (CPU), from a finished run's outputs (or a local copy).

usage:  python narfm53/analysis53.py <outputs/steer53_self> [<figure directory, default <dir>/analysis>]
  fig_dose_response.png   select split: what the learned edit does as its strength s grows (outcome mix and
                          background structure), for both masks
  fig_test_arms.png       test split: outcome mix per arm, and every scene's subject / background preservation
  fig_update_form.png     the update-form comparison: one-step carry-over measured in smoke, and the same edit carried
                          with the old (recompute) vs the new (tfg) rule, per test scene
  fig_test_examples.png   test scenes side by side: reference, learned, matched random, old rule, explicit, post
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core53 as K  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
                                                           "#008a17", "#6a4ce2", "#ec4647")
OUT_COL = {"success": GREEN, "on target, not preserved": YELLOW, "measurable, off target": "#84b9f3",
           "unmeasurable (content changed)": "#b9b9b9"}
ARM_STYLE = {"none": ("reference (no edit)", INK2), "learned": ("learned, new rule", BLUE),
             "random777": ("matched random", ORANGE), "random778": ("matched random", ORANGE),
             "random779": ("matched random", ORANGE), "learned_recompute": ("learned, old rule", AQUA),
             "explicit": ("explicit-target guidance", VIOLET), "explicit_f2": ("explicit-target guidance", VIOLET),
             "post": ("post-processing", GREEN)}

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 11, "figure.dpi": 130})


def jread(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def tidy(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def outcome(c):
    if c["success"]:
        return "success"
    if c["r"] != c["r"]:
        return "unmeasurable (content changed)"
    if c["on_target"]:
        return "on target, not preserved"
    return "measurable, off target"


def stacked(ax, labels, groups, horizontal=False):
    """groups: list of case lists, one per label; draws the outcome mix as stacked bars."""
    pos = np.arange(len(labels))
    base = np.zeros(len(labels))
    for k, col in OUT_COL.items():
        v = np.array([sum(outcome(c) == k for c in g) for g in groups], float)
        if horizontal:
            ax.barh(pos, v, left=base, color=col, height=0.66, edgecolor="white", lw=1.5, label=k)
        else:
            ax.bar(pos, v, bottom=base, color=col, width=0.66, edgecolor="white", lw=1.5, label=k)
        base += v
    return pos


def fig_dose(root, out, th):
    sc = jread(root / "select" / "cases.json")
    if not sc:
        return None
    cs = sc["cases"]
    sel = (jread(root / "select" / "selection.json") or {}).get("selected", {})
    fig, ax = plt.subplots(2, 2, figsize=(12, 7.2), sharex="col", gridspec_kw=dict(height_ratios=[1.15, 1]))
    for j, mask in enumerate(K.MASKS):
        arms = ["none"] + [f"learned_{mask}_s{s:g}" for s in K.S_GRID]
        labels = ["0 (none)"] + [f"{s:g}" for s in K.S_GRID]
        groups = [[c for c in cs if c["arm"] == a] for a in arms]
        pos = stacked(ax[0, j], labels, groups)
        rel = [np.median([c["x0_rel_med"] for c in g if c.get("x0_rel_med")]) if a != "none" else 0
               for a, g in zip(arms, groups)]
        for p, r in zip(pos[1:], rel[1:]):
            ax[0, j].text(p, len(groups[0]) + 0.25, f"edit {r:.0%}\nof ‖x̂0‖", ha="center", fontsize=8, color=INK2)
        if sel.get("mask") == mask:
            k = 1 + K.S_GRID.index(sel["s"])
            ax[0, j].annotate("selected", (pos[k], -0.2), xytext=(pos[k], -1.6), ha="center", fontsize=8,
                              color=BLUE, arrowprops=dict(arrowstyle="->", color=BLUE), annotation_clip=False)
        ax[0, j].set_ylim(0, len(groups[0]) + 1.6)
        ax[0, j].set_title(f"Edit applied {'everywhere' if mask == 'all' else 'to the background only'}")
        ax[0, j].set_ylabel("select scenes")
        tidy(ax[0, j])
        bs = [[c["bg_struct"] for c in g] for g in groups]
        ax[1, j].boxplot(bs, positions=pos, widths=0.5, showfliers=True, patch_artist=True,
                         boxprops=dict(facecolor="#cce3fd", color=BLUE), medianprops=dict(color=INK, lw=1.6),
                         whiskerprops=dict(color=BLUE), capprops=dict(color=BLUE),
                         flierprops=dict(marker="o", ms=4, mfc=BLUE, mec="white"))
        ax[1, j].axhline(th["bg_struct"]["lo"], color=RED, lw=1.2, ls="--")
        ax[1, j].text(pos[-1] + 0.4, th["bg_struct"]["lo"], "pass\nthreshold", color=RED, fontsize=8, va="center")
        ax[1, j].set_xticks(pos, labels)
        ax[1, j].set_xlabel("edit strength s")
        ax[1, j].set_ylabel("background structure kept\n(DINO similarity to blur-matched target)")
        tidy(ax[1, j])
    h, lab = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Select split: stronger learned edits change the background's content instead of blurring it",
                 fontsize=12, fontweight="bold", y=1.045)
    fig.tight_layout()
    p = out / "fig_dose_response.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def fig_arms(root, out, th):
    tc = jread(root / "test" / "cases.json")
    if not tc:
        return None
    cs = tc["cases"]
    order = ["none", "learned", "random777", "random778", "random779", "learned_recompute", "explicit",
             "explicit_f2", "post"]
    arms = [a for a in order if any(c["arm"] == a for c in cs)]
    names = {"none": "reference", "learned": "learned (new rule)", "random777": "random 777",
             "random778": "random 778", "random779": "random 779", "learned_recompute": "learned (old rule)",
             "explicit": "explicit-target", "explicit_f2": "explicit-target (F2)", "post": "post-processing"}
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw=dict(width_ratios=[1, 1.15]))
    groups = [[c for c in cs if c["arm"] == a] for a in arms]
    pos = stacked(ax[0], [names[a] for a in arms], groups, horizontal=True)
    for p_, g in zip(pos, groups):
        k = sum(c["success"] for c in g)
        ax[0].text(len(g) + 0.2, p_, f"{k}/{len(g)}", va="center", fontsize=9, color=INK)
    ax[0].set_yticks(pos, [names[a] for a in arms])
    ax[0].invert_yaxis()
    ax[0].set_xlim(0, max(len(g) for g in groups) + 1.6)
    ax[0].set_xlabel("test scenes (right: successes)")
    ax[0].set_title("Outcome per arm")
    ax[0].legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1.0, -0.36), ncol=2)
    tidy(ax[0], "x")
    seen = set()
    for a in arms:
        lab, col = ARM_STYLE[a]
        g = [c for c in cs if c["arm"] == a]
        x = [c["bg_struct"] for c in g]
        y = [c["int_ssim"] for c in g]
        mk = "o" if a != "post" else "s"
        ax[1].scatter(x, y, s=46, color=col, edgecolor="white", lw=1.2, marker=mk, alpha=0.9,
                      label=None if lab in seen else lab, zorder=3)
        seen.add(lab)
    ax[1].axvline(th["bg_struct"]["lo"], color=RED, lw=1.1, ls="--")
    ax[1].axhline(th["int_ssim"]["lo"], color=RED, lw=1.1, ls="--")
    ax[1].text(th["bg_struct"]["lo"] + 0.004, th["int_ssim"]["lo"] - 0.012, "background threshold →",
               color=RED, fontsize=8, va="top")
    ax[1].text(ax[1].get_xlim()[0] + 0.003, th["int_ssim"]["lo"] + 0.008, "subject threshold", color=RED, fontsize=8)
    ax[1].set_xlabel("background structure kept (higher = same content)")
    ax[1].set_ylabel("subject interior SSIM (higher = subject unchanged)")
    ax[1].set_title("Every test scene: random and learned edits land together")
    ax[1].legend(frameon=True, framealpha=0.95, edgecolor=GRID, fontsize=8, loc="lower right")
    tidy(ax[1], "both")
    fig.tight_layout()
    p = out / "fig_test_arms.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def fig_update(root, out, th):
    sm = jread(root / "smoke.json")
    tc = jread(root / "test" / "cases.json")
    if not (sm and tc):
        return None
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for upd, col, lab in (("recompute", AQUA, "old rule (recompute ε)"), ("tfg", BLUE, "new rule (TFG)")):
        pr = [p for p in sm["propagation"] if p["update"] == upd]
        ks = [p["k"] for p in pr]
        ax[0].plot(ks, [p["coef"] for p in pr], color=col, lw=2, marker="o", ms=8, label=lab)
        ax[0].plot(ks, [p["analytic"] for p in pr], color=col, lw=0, marker="x", ms=10, mew=1.5)
        for k, p in zip(ks, pr):
            ax[0].text(k, p["coef"] + 0.04, f"{p['coef']:.0%}", ha="center", fontsize=9, color=INK)
    ax[0].set_ylim(0, 1.08)
    ax[0].set_xlabel("sampling step (of 50)")
    ax[0].set_ylabel("fraction of an x̂0 edit reaching the next latent")
    ax[0].set_title("Carry-over per step (dots measured, × analytic)")
    ax[0].legend(frameon=False, fontsize=9, loc="center right")
    tidy(ax[0])
    cs = tc["cases"]
    old = {c["case"]: c for c in cs if c["arm"] == "learned_recompute"}
    new = {c["case"]: c for c in cs if c["arm"] == "learned"}
    ref = {c["case"]: c for c in cs if c["arm"] == "none"}
    ids = sorted(set(old) & set(new))
    for i, cid in enumerate(ids):
        ys = [ref[cid]["bg_struct"] if cid in ref else np.nan, old[cid]["bg_struct"], new[cid]["bg_struct"]]
        ax[1].plot([0, 1, 2], ys, color="#9dc8f7", lw=1.2, zorder=1)
        ax[1].scatter([0, 1, 2], ys, color=[INK2, AQUA, BLUE], s=36, edgecolor="white", lw=1, zorder=2)
    ax[1].axhline(th["bg_struct"]["lo"], color=RED, lw=1.1, ls="--")
    ax[1].text(2.12, th["bg_struct"]["lo"], "pass\nthreshold", color=RED, fontsize=8, va="center")
    rold = np.nanmedian([old[c]["r"] for c in ids])
    meas_new = [new[c]["r"] for c in ids if new[c]["r"] == new[c]["r"]]
    ax[1].set_xticks([0, 1, 2], ["no edit", f"same edit, old rule\nmedian blur {rold:.2f} px",
                                 f"same edit, new rule\nblur measurable in {len(meas_new)}/{len(ids)}"])
    ax[1].set_xlim(-0.3, 2.5)
    ax[1].set_ylabel("background structure kept")
    ax[1].set_title("Same edit, 11 test scenes: the new rule delivers it —\nas a content change, not blur")
    tidy(ax[1])
    fig.tight_layout()
    p = out / "fig_update_form.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def fig_examples(root, out, ids=None):
    from PIL import Image
    tc = jread(root / "test" / "cases.json")
    if not tc:
        return None
    cs = {(c["case"], c["arm"]): c for c in tc["cases"]}
    ex = "explicit" if any(a == "explicit" for _, a in cs) else "explicit_f2"
    cols = [("reference", None), ("learned", "learned (new rule)"), ("random777", "matched random"),
            ("learned_recompute", "learned (old rule)"), (ex, "explicit-target"), ("post", "post-processing")]
    if ids is None:
        ids = sorted({c for c, _ in cs})[:4]
    ids = [i for i in ids if (root / "test" / i / "learned.png").exists()]
    if not ids:
        return None
    fig, axs = plt.subplots(len(ids), len(cols), figsize=(2.55 * len(cols), 2.85 * len(ids)))
    axs = np.atleast_2d(axs)
    for r, cid in enumerate(ids):
        for j, (arm, title) in enumerate(cols):
            a = axs[r, j]
            a.axis("off")
            f = root / "data" / "test" / "scenes" / cid / "final.png" if arm == "reference" else \
                root / "test" / cid / f"{arm}.png"
            if not f.exists():
                continue
            a.imshow(Image.open(f))
            if arm == "reference":
                lab = f"{cid}: reference"
            else:
                c = cs.get((cid, arm))
                r_ = "unmeasurable" if c is None or c["r"] != c["r"] else f"r = {c['r']:.1f} px"
                v = "✓" if c and c["success"] else "✗"
                lab = f"{title}\n{r_}  {v}"
            a.set_title(lab, fontsize=8.5, color=INK)
    fig.suptitle("Test scenes (✓ = success: 3 ± 1.33 px background blur, subject and background preserved)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    p = out / "fig_test_examples.png"
    fig.savefig(p, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return p


def main(root, out, ids=None):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pj = jread(root / "data" / "pres" / "pres.json") or {}
    th = pj.get("thresholds") or dict(bg_struct=dict(lo=0.844), int_ssim=dict(lo=0.688))
    for f in (fig_dose, fig_arms, fig_update):
        p = f(root, out, th)
        if p:
            print(f"wrote {p}")
    p = fig_examples(root, out, ids)
    if p:
        print(f"wrote {p}")


if __name__ == "__main__":
    r = sys.argv[1] if len(sys.argv) > 1 else "outputs/steer53_self"
    main(r, sys.argv[2] if len(sys.argv) > 2 else str(Path(r) / "analysis"),
         sys.argv[3].split(",") if len(sys.argv) > 3 else None)
