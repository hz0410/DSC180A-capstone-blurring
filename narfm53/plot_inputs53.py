"""Round 53 input diagnostics (CPU): plots of what the self-contained stages built, before any steering result exists.

usage:  python narfm53/plot_inputs53.py <outputs/steer53_self directory (or a local copy)> [<figure directory>]
Writes, when the inputs exist:
  fig_inputs_camedit.png   CamEdit pairs: measured added background blur of the pairs used, and why candidates were
                           rejected (these pairs train the NA-RFM direction)
  fig_inputs_scenes.png    generated reference scenes: subject vs background area against the eligibility rule, and
                           generation time per scene
  fig_inputs_budget.png    GPU-hours used per stage against the stage caps (old and current)
  fig_inputs_tiles.png     select-split references with the background tiles where blur is measured
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
SPLIT_COLOR = {"train": BLUE, "val": ORANGE, "test": AQUA}
OLD_CAPS = dict(data=1.5, direction=0.8, scenes=0.8, thresholds=0.3, smoke=0.2, select=1.2, test=1.2, confirm=1.5)
NEW_CAPS = dict(data=1.5, direction=0.8, scenes=1.6, thresholds=0.6, smoke=0.3, select=2.5, test=2.5, confirm=3.0)
SUBJ_MIN, BG_MIN = 0.005, 0.02

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 11, "figure.dpi": 130})


def jread(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def tidy(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_camedit(root, out):
    pj = jread(root / "data" / "camedit" / "pairs.json")
    dj = jread(root / "data" / "direction" / "direction.json")
    if not pj:
        return None
    pairs, s = pj["pairs"], pj["summary"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw=dict(width_ratios=[1.35, 1]))
    bins = np.arange(1, 12.5, 0.5)
    data = [[p["r"] for p in pairs if p["split"] == sp] for sp in ("train", "val", "test")]
    ax[0].hist(data, bins=bins, stacked=True, color=[SPLIT_COLOR[k] for k in ("train", "val", "test")],
               edgecolor="white", linewidth=1,
               label=[f"{k} ({len(d)})" for k, d in zip(("train", "val", "test"), data)])
    med = float(np.median([p["r"] for p in pairs]))
    ax[0].axvline(med, color=INK, lw=1.2, ls="--")
    ax[0].text(med + 0.15, ax[0].get_ylim()[1] * 0.92, f"median {med:.2f} px", color=INK, fontsize=9)
    ax[0].axvspan(3 - 1.33, 3 + 1.33, color=YELLOW, alpha=0.12, lw=0)
    ax[0].text(3, ax[0].get_ylim()[1] * 0.80, "round-53 target\n3 ± 1.33 px", ha="center", color=INK2, fontsize=8)
    ax[0].set_xlabel("measured added background blur r in the CamEdit pair (px)")
    ax[0].set_ylabel("pairs")
    ax[0].set_title(f"{len(pairs)} CamEdit pairs used to learn the blur direction")
    ax[0].legend(frameon=False, title="split (pairs)", fontsize=9)
    tidy(ax[0])
    rej = s["reject"]
    labels = ["candidates\n(focal ≥ 0.7)", "rejected: subject\nregion also blurred", "rejected: blur\nunmeasurable",
              "rejected: blur\nout of 1–12 px", "used"]
    vals = [s["n_candidates"], rej["near_blurred"], rej["unmeasurable"], rej["r_out_of_range"], s["n_used"]]
    cols = [INK2, ORANGE, ORANGE, ORANGE, BLUE]
    y = np.arange(len(vals))[::-1]
    ax[1].barh(y, vals, color=cols, height=0.62)
    for yy, v in zip(y, vals):
        ax[1].text(v + 8, yy, f"{int(v)}", va="center", color=INK, fontsize=9)
    ax[1].set_yticks(y, labels, fontsize=9)
    ax[1].set_xlabel("pairs (rejection reasons overlap)")
    ttl = "Filtering of the CamEdit focal shard"
    if dj:
        ttl += f"\nretrained direction: test AUC {dj['test_auc_raw']:.3f}, paired acc {dj['test_pacc']:.2f}"
    ax[1].set_title(ttl, fontsize=10)
    ax[1].set_xlim(0, max(vals) * 1.15)
    tidy(ax[1], "x")
    fig.tight_layout()
    p = out / "fig_inputs_camedit.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_scenes(root, out):
    mans = {sp: jread(root / "data" / sp / "manifest.json") for sp in ("train", "select", "test")}
    mans = {k: v["scenes"] for k, v in mans.items() if v}
    if not mans:
        return None
    fig, ax0 = plt.subplots(figsize=(8, 4.6))
    ax = [ax0]
    col = {"train": BLUE, "select": ORANGE, "test": AQUA}
    for sp, m in mans.items():
        xs = np.clip(np.array([v["subj_area"] for v in m.values()]), 0.003, None)   # area 0 drawn at the left edge
        ys = np.array([v["bg_area"] for v in m.values()])
        el = np.array([v["eligible"] for v in m.values()])
        ax[0].scatter(xs[el], ys[el], s=40, color=col[sp], edgecolor="white", lw=1.5, label=f"{sp}: {el.sum()} eligible")
        if (~el).any():
            ax[0].scatter(xs[~el], ys[~el], s=60, marker="x", color=col[sp], lw=2,
                          label=f"{sp}: {(~el).sum()} excluded")
    ax[0].axvline(SUBJ_MIN, color=INK2, lw=1, ls=":")
    ax[0].axhline(BG_MIN, color=INK2, lw=1, ls=":")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("subject area (fraction of image, log)")
    ax[0].set_ylabel("background area (fraction of image)")
    ax[0].set_title("Reference scenes vs the eligibility rule (dotted lines)")
    ax[0].legend(frameon=False, fontsize=8, loc="upper right")
    tidy(ax[0], "both")
    allsec = [v["seconds"] for m in mans.values() for v in m.values() if "seconds" in v]
    ax[0].set_title(f"Reference scenes vs the eligibility rule (dotted lines)\n{len(allsec)} scenes, median "
                    f"{np.median(allsec):.0f} s each, {sum(allsec) / 3600:.2f} GPU-h in total", fontsize=10)
    fig.tight_layout()
    p = out / "fig_inputs_scenes.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_budget(root, out):
    L = jread(root / "ledger.json")
    if not L:
        return None
    used = L["stage_h"]
    stages = list(NEW_CAPS)
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    y = np.arange(len(stages))[::-1]
    ax.barh(y + 0.18, [NEW_CAPS[s] for s in stages], height=0.32, color="#cce3fd", label="current cap")
    ax.barh(y - 0.18, [used.get(s, 0) for s in stages], height=0.32, color=BLUE, label="used so far")
    for yy, s in zip(y, stages):
        ax.plot([OLD_CAPS[s]] * 2, [yy - 0.38, yy + 0.38], color=ORANGE, lw=2.2,
                label="first-run cap" if s == stages[0] else None)
        u = used.get(s, 0)
        if u:
            ax.text(u + 0.04, yy - 0.18, f"{u:.2f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, stages)
    ax.set_xlabel("GPU-hours")
    gpu = L["sessions"][-1]["gpu"] if L.get("sessions") else ""
    ax.set_title(f"GPU time per stage ({gpu}; total used {sum(s['h'] for s in L['sessions']):.2f} h "
                 f"over {len(L['sessions'])} pod sessions)")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    tidy(ax, "x")
    fig.tight_layout()
    p = out / "fig_inputs_budget.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_tiles(root, out, split="select", ncol=3):
    from PIL import Image
    from matplotlib.patches import Rectangle
    m = jread(root / "data" / split / "manifest.json")
    if not m:
        return None
    ids = sorted(m["scenes"])
    rows = int(np.ceil(len(ids) / ncol))
    fig, axs = plt.subplots(rows, ncol, figsize=(4 * ncol, 4.5 * rows))
    axs = np.atleast_1d(axs).ravel()
    for a in axs:
        a.axis("off")
    for a, cid in zip(axs, ids):
        d = root / "data" / split / "scenes" / cid
        if not (d / "final.png").exists():
            continue
        a.imshow(Image.open(d / "final.png"))
        rj = jread(d / "regions.npz.json") or {}
        for t in rj.get("tiles", []):
            a.add_patch(Rectangle((t["x"], t["y"]), 64, 64, fill=False, ec=YELLOW, lw=1.6))
        v = m["scenes"][cid]
        a.set_title(f"{cid} · {v['noun']} · subject {v['subj_area']:.0%}, bg {v['bg_area']:.0%}, "
                    f"{len(rj.get('tiles', []))} tiles", fontsize=9)
    fig.suptitle(f"{split} references: yellow squares = background tiles where added blur r is measured",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(h_pad=2.0)
    p = out / "fig_inputs_tiles.png"
    fig.savefig(p, dpi=100)
    plt.close(fig)
    return p


def main(root, out):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    made = [f(root, out) for f in (fig_camedit, fig_scenes, fig_budget, fig_tiles)]
    for p in made:
        if p:
            print(f"wrote {p}")


if __name__ == "__main__":
    r = sys.argv[1] if len(sys.argv) > 1 else "outputs/steer53_self"
    main(r, sys.argv[2] if len(sys.argv) > 2 else str(Path(r) / "analysis"))
