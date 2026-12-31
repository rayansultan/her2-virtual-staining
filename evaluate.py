"""
evaluate.py - final comparison on the TEST set (run once, after all training is finished).

  table_quality.csv    PSNR, SSIM, brown (DAB) error        -> does it LOOK right?
  table_diagnosis.csv  accuracy, macro-F1, weighted kappa   -> can we still DIAGNOSE from it?
  confusion_*.csv, predictions.csv and all figures for the slides
"""
import os
import csv
import glob
import pickle
import argparse

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (accuracy_score, f1_score, recall_score,
                             cohen_kappa_score, confusion_matrix)

from common import CLASSES, load_split, to_uint8, rgb_to_hed, psnr_ssim, write_csv
from train_gan import build_generator
from train_judges import Judge, predict, stack

TITLES = {"m1": "M1 pix2pix", "m2": "M2 + classical", "m3": "M3 + HER2-aware", "real": "Real IHC"}
COLORS = {"real": "#666666", "m1": "#257de0", "m2": "#f47230", "m3": "#00b894"}
EXTRA = ["#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
BLUES = LinearSegmentedColormap.from_list("b", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "text.color": "#191919", "axes.labelcolor": "#666666",
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.edgecolor": "#cccccc"})


def save(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


@torch.no_grad()
def generate(ckpt, he, device, bs=16):
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    G = build_generator(ck["cfg"]).to(device)
    G.load_state_dict(ck["G"])
    G.eval()
    return np.concatenate([to_uint8(G(x.to(device))[0]) for x in he.split(bs)])


def mean_dab(images):
    return np.concatenate([rgb_to_hed(x)[:, 2].mean((1, 2)).numpy() for x in stack(images).split(64)])


def scores(y, p):
    return (accuracy_score(y, p), f1_score(y, p, average="macro", labels=range(4), zero_division=0),
            cohen_kappa_score(y, p, weights="quadratic", labels=range(4)))


def bootstrap(y, p, n=1000):
    """95% interval: repeat the measurement on 1000 random re-samplings of the test set."""
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        vals.append(scores(y[i], p[i]))
    return np.nanpercentile(np.array(vals), [2.5, 97.5], axis=0)


# ----------------------------------------------------------------- figures
def pick_examples(y, per_class=1):
    """Fixed rule (middle image of each class), so nobody can say we picked the best ones."""
    out = []
    for c in range(4):
        idx = np.where(y == c)[0]
        out += [int(idx[int(len(idx) * (k + 1) / (per_class + 1))]) for k in range(per_class)] if len(idx) else []
    return out


def grid(columns, rows, y, path):
    fig, ax = plt.subplots(len(rows), len(columns), squeeze=False,
                           figsize=(2.1 * len(columns), 2.15 * len(rows)))
    for r, i in enumerate(rows):
        for c, (title, imgs, kw) in enumerate(columns):
            a = ax[r, c]
            a.imshow(imgs[i], **kw)
            a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(False)
            if r == 0:
                a.set_title(title, fontsize=11)
            if c == 0:
                a.set_ylabel(f"HER2 {CLASSES[y[i]]}", fontsize=11, color="#191919")
    fig.subplots_adjust(wspace=0.03, hspace=0.03)
    save(fig, path)


def fig_deconvolution(ihc, y, path):
    rows = pick_examples(y)
    hed = {i: rgb_to_hed(stack(ihc[i:i + 1]))[0].numpy() for i in rows}
    top = max(np.percentile(h[2], 99.5) for h in hed.values())
    toph = max(np.percentile(h[0], 99.5) for h in hed.values())
    brown = LinearSegmentedColormap.from_list("dab", ["#ffffff", "#7a4a1e"])
    blue = LinearSegmentedColormap.from_list("hem", ["#ffffff", "#2b3f8c"])
    grid([("Real IHC", ihc, {}),
          ("Hematoxylin (nuclei)", {i: h[0] for i, h in hed.items()}, dict(cmap=blue, vmin=0, vmax=toph)),
          ("DAB (HER2 protein)", {i: h[2] for i, h in hed.items()}, dict(cmap=brown, vmin=0, vmax=top))],
         rows, y, path)


def fig_confusion(cms, path):
    fig, ax = plt.subplots(1, len(cms), figsize=(3.1 * len(cms), 3.4), squeeze=False)
    for a, (title, cm) in zip(ax[0], cms):
        pct = cm / cm.sum(1, keepdims=True).clip(min=1)
        a.imshow(pct, cmap=BLUES, vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                a.text(j, i, f"{pct[i, j] * 100:.0f}%\n({cm[i, j]})", ha="center", va="center",
                       fontsize=8.5, color="white" if pct[i, j] > 0.45 else "#191919")
        a.set_xticks(range(4), CLASSES); a.set_yticks(range(4), CLASSES)
        a.set_title(title, fontsize=11); a.set_xlabel("Predicted HER2")
        a.tick_params(length=0)
        for s in a.spines.values():
            s.set_visible(False)
    ax[0, 0].set_ylabel("True HER2")
    fig.tight_layout()
    save(fig, path)


def fig_kappa(rows, colors, path):
    judges = list(dict.fromkeys(r["judge"] for r in rows))
    fig, ax = plt.subplots(1, len(judges), figsize=(4.6 * len(judges), 3.4), sharey=True, squeeze=False)
    for a, j in zip(ax[0], judges):
        rs = [r for r in rows if r["judge"] == j]
        for x, r in enumerate(rs):
            v = r["weighted_kappa"]
            a.bar(x, v, 0.55, color=colors[r["key"]])
            a.errorbar(x, v, yerr=[[max(0, v - r["kappa_low"])], [max(0, r["kappa_high"] - v)]],
                       color="#191919", lw=1, capsize=3)
            a.text(x, max(v, r["kappa_high"]) + 0.03, f"{v:.2f}", ha="center")
        a.set_xticks(range(len(rs)), [r["images"].replace(" ", "\n", 1) for r in rs])
        a.axhline(0, color="#cccccc", lw=0.8)
        a.set_ylim(min(0, min(r["kappa_low"] for r in rs) - 0.05), 1.12)
        a.set_title(f"Judge: {j}", fontsize=11)
        a.tick_params(length=0)
    ax[0, 0].set_ylabel("Weighted kappa (95% CI)")
    fig.tight_layout()
    save(fig, path)


def fig_curves(runs, keys, titles, colors, path):
    panels = [("val_psnr", "PSNR (dB), higher is better"), ("val_ssim", "SSIM, higher is better"),
              ("val_dab_err", "Brown (DAB) error, lower is better")]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    for k in keys:
        path_h = os.path.join(runs, k, "history.csv")
        if not os.path.exists(path_h):
            continue
        rows = [r for r in csv.DictReader(open(path_h)) if r["val_psnr"]]
        for a, (col, title) in zip(ax, panels):
            a.plot([int(r["epoch"]) for r in rows], [float(r[col]) for r in rows], lw=2, marker="o",
                   ms=4, color=colors[k], label=titles[k])
            a.set_title(title, fontsize=11); a.set_xlabel("Epoch (validation set)")
            a.grid(axis="y", color="#eeeeee")
    ax[0].legend(frameon=False)
    fig.tight_layout()
    save(fig, path)


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    figs = os.path.join(args.out, "figures")
    os.makedirs(figs, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    test = load_split(args.data_root, "test")
    y, he = test["label"], stack(test["HE"])

    found = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(args.runs, "*", "final.pt")))
    keys = [k for k in ("m1", "m2", "m3") if k in found] + [k for k in found if k not in ("m1", "m2", "m3")]
    if not keys:
        raise SystemExit("No trained method found (runs/*/final.pt).")
    titles = {**{k: k for k in keys}, **TITLES}
    colors = dict(COLORS)
    for n, k in enumerate(k for k in keys if k not in COLORS):
        colors[k] = EXTRA[n] if n < len(EXTRA) else "#999999"
    images = {"real": test["IHC"]}
    for k in keys:
        print("Generating with", k, flush=True)
        images[k] = generate(os.path.join(args.runs, k, "final.pt"), he, device)

    # ---- table 1: image quality
    dab_real = mean_dab(test["IHC"])
    quality = []
    for k in keys:
        ps = np.array([psnr_ssim(r, f) for r, f in zip(test["IHC"], images[k])])
        dab = mean_dab(images[k])
        row = {"method": titles[k], "PSNR": round(ps[:, 0].mean(), 3), "SSIM": round(ps[:, 1].mean(), 4),
               "DAB_error": round(float(np.abs(dab - dab_real).mean()), 4),
               "DAB_correlation": round(float(np.corrcoef(dab, dab_real)[0, 1]), 3)}
        for c in range(4):
            m = y == c
            row[f"PSNR_{CLASSES[c]}"] = round(ps[m, 0].mean(), 2) if m.any() else ""
            row[f"SSIM_{CLASSES[c]}"] = round(ps[m, 1].mean(), 3) if m.any() else ""
        quality.append(row)
    write_csv(os.path.join(args.out, "table_quality.csv"), quality)

    # ---- table 2: diagnosis by the two judges
    jd = os.path.join(args.runs, "judges")
    ck = torch.load(os.path.join(jd, "judge_cnn.pt"), map_location=device, weights_only=False)
    cnn = Judge(False).to(device)
    cnn.load_state_dict(ck["model"])
    with open(os.path.join(jd, "judge_classical.pkl"), "rb") as f:
        classical = pickle.load(f)
    judges = {"ResNet-18": lambda im: predict(cnn, stack(im), device), "Classical + SVM": classical.predict}

    diagnosis, preds, cms = [], {"file": test["names"], "true": y}, {}
    for jname, judge in judges.items():
        for k in ["real"] + keys:
            p = judge(images[k])
            preds[f"{jname} | {titles[k]}"] = p
            acc, f1, kap = scores(y, p)
            lo, hi = bootstrap(y, p)
            rec = recall_score(y, p, average=None, labels=range(4), zero_division=0)
            diagnosis.append({"judge": jname, "images": titles[k], "key": k,
                              "accuracy": round(acc, 4), "acc_low": round(lo[0], 4), "acc_high": round(hi[0], 4),
                              "macro_F1": round(f1, 4), "weighted_kappa": round(kap, 4),
                              "kappa_low": round(lo[2], 4), "kappa_high": round(hi[2], 4),
                              **{f"recall_{CLASSES[c]}": round(rec[c], 3) for c in range(4)}})
            cm = confusion_matrix(y, p, labels=range(4))
            cms.setdefault(jname, []).append((titles[k], cm))
            tag = "cnn" if jname.startswith("ResNet") else "classical"
            np.savetxt(os.path.join(args.out, f"confusion_{tag}_{k}.csv"), cm, fmt="%d", delimiter=",")
    # optional third comparison: direct H&E -> HER2, if train_judges.py --stain HE was run
    he_path = os.path.join(jd, "judge_cnn_HE.pt")
    if os.path.exists(he_path):
        cnn.load_state_dict(torch.load(he_path, map_location=device, weights_only=False)["model"])
        acc, f1, kap = scores(y, predict(cnn, he, device))
        print(f"Direct H&E classifier: accuracy {acc:.4f}, macro-F1 {f1:.4f}, weighted kappa {kap:.4f}")
        with open(os.path.join(args.out, "direct_HE.txt"), "w") as f:
            f.write(f"accuracy {acc:.4f}\nmacro_F1 {f1:.4f}\nweighted_kappa {kap:.4f}\n")

    # majority baseline: what accuracy does a judge get by always answering the biggest class?
    print(f"\nAlways answering the biggest class gives accuracy {np.bincount(y).max() / len(y):.4f}")
    write_csv(os.path.join(args.out, "table_diagnosis.csv"), diagnosis)
    write_csv(os.path.join(args.out, "predictions.csv"),
              [dict(zip(preds, r)) for r in zip(*preds.values())])

    # ---- figures
    ex = pick_examples(y)
    grid([("H&E (input)", test["HE"], {}), ("HER2 IHC (target)", test["IHC"], {})], ex, y,
         os.path.join(figs, "fig1_dataset.png"))
    fig_deconvolution(test["IHC"], y, os.path.join(figs, "fig2_stain_separation.png"))
    fig_curves(args.runs, keys, titles, colors, os.path.join(figs, "fig3_curves.png"))
    grid([("H&E (input)", test["HE"], {})] + [(titles[k], images[k], {}) for k in keys] +
         [("Real IHC", test["IHC"], {})], pick_examples(y, 2), y, os.path.join(figs, "fig4_qualitative.png"))
    fig_confusion(cms["ResNet-18"], os.path.join(figs, "fig5_confusion_cnn.png"))
    fig_confusion(cms["Classical + SVM"], os.path.join(figs, "fig6_confusion_classical.png"))
    fig_kappa(diagnosis, colors, os.path.join(figs, "fig7_kappa.png"))
    # failure cases: the CNN reads the REAL image correctly but the generated one very wrongly
    real_ok = preds[f"ResNet-18 | {titles['real']}"] == y
    err = np.abs(preds[f"ResNet-18 | {titles[keys[-1]]}"] - y) * real_ok
    worst = [int(i) for i in np.argsort(-err, kind="stable")[:4] if err[i] > 0]
    if worst:
        grid([("H&E (input)", test["HE"], {}), (titles[keys[-1]], images[keys[-1]], {}),
              ("Real IHC", test["IHC"], {})], worst, y, os.path.join(figs, "fig8_failures.png"))

    print("\n=== IMAGE QUALITY (test) ===")
    for r in quality:
        print(f"{r['method']:18s} PSNR {r['PSNR']:.2f}  SSIM {r['SSIM']:.4f}  DAB error {r['DAB_error']:.4f}  DAB corr {r['DAB_correlation']:.3f}")
    print("\n=== DIAGNOSIS (test) ===")
    for r in diagnosis:
        print(f"{r['judge']:16s} on {r['images']:18s} acc {r['accuracy']:.3f}  F1 {r['macro_F1']:.3f}  "
              f"kappa {r['weighted_kappa']:.3f} [{r['kappa_low']:.3f}, {r['kappa_high']:.3f}]  recall 3+ {r['recall_3+']:.2f}")
    print("\nSaved to", args.out)


if __name__ == "__main__":
    main()
