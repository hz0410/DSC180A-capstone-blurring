"""Round 53 self-contained mode (SELF=1): rebuild every input that normal mode copies from the previous user's
outputs, with the same code paths, prompts, seeds and rules as rounds 48-51. Nothing here reads outputs/pareto48L,
outputs/steer50 or outputs/steer51.

  data        CamEdit50K focal shard 001 -> same-scene sharp / blurred pairs (round 48 data48.build, unchanged;
              downloads ~4 GB once, extracts 512 px crops, deletes the tar)
  direction   encoder activations (down_blocks.3.resnets.1) of every pair at sigma = SIG_COLLECT, then the NA-RFM
              direction with round 50's fit (night50.fit_dir: DualRFM, 5 iterations, top-1); gate: test AUC >= 0.75
              and paired accuracy >= 0.70 (round 50 E3 rule)
  scenes      unsteered SD 1.5 references + frozen regions for prompts51 train (until 31 eligible), select, test,
              with the round 51 sampler arithmetic (core53.sample, 'none' arm) and round 48's region pipeline
  thresholds  round 51 G1 rule (pres52): 1st percentile of int_dino, int_hf, int_ssim, bg_struct and 99th of int_hf
              over the should-pass cases (identity, post-blur 1.5/3/4.5, JPEG q85, VAE round trips) of the first 31
              eligible train scenes; the subject-softening cases (P1) are scored as a sanity check

Layout (under outputs/steer53_self/data): camedit/, direction/enc_direction.pt + direction.json,
<split>/manifest.json + <split>/scenes/<id>/{final.png, regions.npz}, pres/pres.json.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_erosion

import core53 as K

N_CALIB = 31


def _j(p, d=None):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else d


def _w(p, o):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(o, indent=1, default=float))


def eligible(R):
    return bool(R["subj_area"] >= 0.005 and R["bg_area"] >= 0.02)


# ---------------------------------------------------------------- data
def build_camedit(root, log):
    """Round 48 stage 1, unchanged (data48.build). Returns the pairs.json summary."""
    import data48
    if not (root / "camedit" / "pairs.json").exists():
        log("CamEdit: downloading shard 001 and extracting pairs (data48.build; ~4 GB download, deleted afterwards)")
        data48.build(root)
    s = _j(root / "camedit" / "pairs.json")["summary"]
    log(f"CamEdit pairs: {s['n_used']} used, by split {s['by_split']}")
    return s


# ---------------------------------------------------------------- direction
@torch.no_grad()
def collect_enc(sd, C, narfm48, root, log):
    """= night50.collect_enc with paths under root (same noise seed per scene, same sigma, empty prompt)."""
    f = root / "direction" / "acts_enc.pt"
    if f.exists():
        return torch.load(f)
    pairs = _j(root / "camedit" / "pairs.json")["pairs"]
    t_c = int((sd.sig_all - C.SIG_COLLECT).abs().argmin())
    empty = sd.embed([""])
    h = sd.hook("enc")
    h.capture = True
    H, y, sids, splits = [], [], [], []
    for i, p in enumerate(pairs):
        ims = [np.asarray(Image.open(root / "camedit" / "pairs" / f"{p['id']}_{s}.png").convert("RGB"))
               for s in ("s", "b")]
        x = torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2).float().cuda() / 127.5 - 1
        z0 = sd.vae32.encode(x).latent_dist.mean * sd.sf
        eps = torch.randn((1, 4, 64, 64), generator=torch.Generator().manual_seed(narfm48.scene_seed(p["id"])))
        eps = eps.cuda().expand(2, -1, -1, -1)
        tt = torch.full((2,), t_c, device="cuda", dtype=torch.long)
        zt = sd.sched.add_noise(z0, eps, tt)
        sd.unet(zt.to(sd.dt), tt, encoder_hidden_states=empty.expand(2, -1, -1))
        H.append(h.last.float().flatten(1).half().cpu())
        y += [0, 1]
        sids += [p["id"]] * 2
        splits += [p["split"]] * 2
        if (i + 1) % 100 == 0:
            log(f"direction: activations {i + 1}/{len(pairs)}")
    h.capture, h.last = False, None
    res = dict(t=t_c, sigma=float(sd.sig_all[t_c]), H=torch.cat(H), y=torch.tensor(y), sids=sids, splits=splits)
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save(res, f)
    return res


def train_direction(sd, C, N, narfm48, root, log):
    out = root / "direction"
    if (out / "direction.json").exists():
        return _j(out / "direction.json")
    acts = collect_enc(sd, C, narfm48, root, log)
    H, y = acts["H"], acts["y"].numpy()
    sp, sids = np.array(acts["splits"]), np.array(acts["sids"])
    tr, va, te = (np.flatnonzero(sp == s) for s in ("train", "val", "test"))
    d, vauc = N.fit_dir(H, y, tr, va)                                  # round 50's fit, unchanged
    torch.save(d, out / "enc_direction.pt")
    pr = (H[te].float() @ K.unit(d)).numpy()
    r = dict(n=dict(train=len(tr) // 2, val=len(va) // 2, test=len(te) // 2), sigma=acts["sigma"],
             dim=int(d.numel()), upstream_val_auc=vauc, test_auc_raw=narfm48.auc(pr, y[te]),
             test_pacc=narfm48.paired_acc(pr, y[te], sids[te]))
    r["ok"] = bool(np.isfinite(r["test_auc_raw"]) and r["test_auc_raw"] >= 0.75 and r["test_pacc"] >= 0.70)
    _w(out / "direction.json", r)
    log(f"direction: val AUC {vauc:.3f}, test AUC {r['test_auc_raw']:.3f}, paired acc {r['test_pacc']:.3f} "
        f"-> {'ok' if r['ok'] else 'FAILED the round-50 gate'}")
    return r


# ---------------------------------------------------------------- scenes
def gen_scenes(X, Mx, root, split, cases, L, stage, log, stop_after_eligible=None):
    """Unsteered references + regions, resumable. cases: [(cid, prompt, noun, seed)] in the order to generate."""
    mp = root / split / "manifest.json"
    man = _j(mp) or dict(split=split, scenes={})
    for cid, prompt, noun, seed in cases:
        if stop_after_eligible is not None and \
                sum(v["eligible"] for v in man["scenes"].values()) >= stop_after_eligible:
            break
        if cid in man["scenes"]:
            continue
        if L.left(stage) <= 0:
            log(f"scenes {split}: budget reached")
            return None
        t0 = time.time()
        d = root / split / "scenes" / cid
        d.mkdir(parents=True, exist_ok=True)
        y, _ = X.run(prompt, seed, K.Arm("none"), None)
        Image.fromarray(np.asarray(y).astype(np.uint8)).save(d / "final.png")
        R = Mx.regions(X.M, Mx.arr(np.asarray(y).astype(np.uint8)), noun)
        Mx.save_regions(d / "regions.npz", R)
        man["scenes"][cid] = dict(prompt=prompt, noun=noun, seed=seed, subj_area=R["subj_area"], bg_area=R["bg_area"],
                                  n_tiles=len(R["tiles"]), eligible=eligible(R), seconds=time.time() - t0)
        _w(mp, man)
        L.tick()
    n = sum(v["eligible"] for v in man["scenes"].values())
    log(f"scenes {split}: {len(man['scenes'])} generated, {n} eligible")
    return man


# ---------------------------------------------------------------- thresholds
def thresholds(X, Pm, root, L, stage, log):
    f = root / "pres" / "pres.json"
    res = _j(f) or dict(rule="pres52 G1: 1st percentile (int_hf also 99th) over calibration should-pass cases",
                        cases=[])
    if "thresholds" in res:
        return res["thresholds"]
    man = _j(root / "train" / "manifest.json")["scenes"]
    ids = sorted(c for c, v in man.items() if v["eligible"])[:N_CALIB]
    res["calib"] = ids
    done = {(c["case"], c["kind"]) for c in res["cases"]}
    for i, cid in enumerate(ids):
        d = root / "train" / "scenes" / cid
        y = np.asarray(Image.open(d / "final.png").convert("RGB")).astype(np.float64)
        R = X.Mx.load_regions(d / "regions.npz")
        al = torch.from_numpy(X.Mx.feather(R["subject"])[..., 0]).float().cuda()
        n2 = Pm.post(X.P, y, al, 3.0)
        variants = {"N1_identity": y, "N2_blur1.5": Pm.post(X.P, y, al, 1.5), "N2_blur3": n2,
                    "N2_blur4.5": Pm.post(X.P, y, al, 4.5), "N3_jpeg85": Pm.jpeg(n2), "N4_vae_ref": Pm.vae_rt(X.A, y),
                    "N4_vae_blur3": Pm.vae_rt(X.A, n2)}
        inner = binary_erosion(R["subject"].astype(bool), iterations=8)
        for rs in (1.0, 2.0):
            sb = Pm.post(X.P, y, torch.zeros_like(al), rs)
            v = y.copy()
            v[inner] = sb[inner]
            variants[f"P1_soften{rs:g}"] = v
        for kind, x in variants.items():
            if (cid, kind) not in done:
                res["cases"].append(dict(case=cid, kind=kind, **X.P.score(y, x, R, al)))
        _w(f, res)
        L.tick()
        if L.left(stage) <= 0:
            log("thresholds: budget reached")
            return None
    cal = [c for c in res["cases"] if c["kind"][0] == "N"]
    th = {}
    for m in ("int_dino", "int_hf", "int_ssim", "bg_struct"):
        v = np.array([c[m] for c in cal], float)
        th[m] = dict(lo=float(np.percentile(v[np.isfinite(v)], 1)))
    hv = np.array([c["int_hf"] for c in cal], float)
    th["int_hf"]["hi"] = float(np.percentile(hv[np.isfinite(hv)], 99))
    soft = [c for c in res["cases"] if c["kind"].startswith("P1")]
    caught = sum(not (c["int_dino"] >= th["int_dino"]["lo"] and th["int_hf"]["lo"] <= c["int_hf"] <= th["int_hf"]["hi"]
                      and c["int_ssim"] >= th["int_ssim"]["lo"]) for c in soft)
    res["thresholds"] = th
    res["sanity_P1_detected"] = dict(detected=caught, n=len(soft))
    _w(f, res)
    log(f"thresholds frozen: {json.dumps(th)}; subject softening detected {caught}/{len(soft)}")
    return th
