"""
train_gan.py - trains ONE of the three methods.

  --method m1   basic pix2pix                       (baseline)
  --method m2   m1 + classical image processing     (stain separation in input and loss)
  --method m3   m2 + HER2-aware generator + stronger discriminator

Every technique can be switched on/off alone for an ablation, e.g.
  python train_gan.py --method m2 --set lambda_dab=0 --name m2_no_dab ...
If the job is stopped, run the same command again: it continues from last.pt.
"""
import os
import csv
import time
import json
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common import (set_seed, load_split, PairDataset, balanced_sampler, to_uint8,
                    dab_map, psnr_ssim)
from models import UNetGenerator, PatchDiscriminator, MultiScaleDiscriminator

METHODS = {
    "m1": dict(up_mode="deconv", stain_input=False, balanced=False, class_head=False,
               multiscale_d=False, lambda_l1=100.0, lambda_dab=0.0, lambda_fm=0.0, lambda_cls=0.0),
    "m2": dict(up_mode="resize", stain_input=True, balanced=True, class_head=False,
               multiscale_d=False, lambda_l1=50.0, lambda_dab=50.0, lambda_fm=0.0, lambda_cls=0.0),
    "m3": dict(up_mode="resize", stain_input=True, balanced=True, class_head=True,
               multiscale_d=True, lambda_l1=50.0, lambda_dab=50.0, lambda_fm=10.0, lambda_cls=1.0),
}


def parse_overrides(cfg, items):
    for it in items:
        k, v = it.split("=", 1)
        if k not in cfg:
            raise SystemExit(f"Unknown setting '{k}'. Known: {list(cfg)}")
        old = cfg[k]
        cfg[k] = v.lower() in ("1", "true") if isinstance(old, bool) else type(old)(v)
    if cfg["lambda_cls"] > 0 and not cfg["class_head"]:
        raise SystemExit("lambda_cls > 0 needs class_head=true")
    if cfg["lambda_fm"] > 0 and not cfg["multiscale_d"]:
        raise SystemExit("lambda_fm > 0 needs multiscale_d=true")
    return cfg


def build_generator(cfg):
    return UNetGenerator(cfg["up_mode"], cfg["stain_input"], cfg["class_head"])


# ------------------------------------------------------------------ losses
def gan_loss(pred, is_real, multiscale):
    """pred = discriminator output. m1/m2: cross-entropy. m3: least squares, averaged on scales."""
    if not multiscale:
        p = pred[-1]
        return F.binary_cross_entropy_with_logits(p, torch.full_like(p, float(is_real)))
    return sum(((f[-1] - float(is_real)) ** 2).mean() for f in pred) / len(pred)


def feature_matching(real, fake):
    """The fake should produce the same discriminator features as the real image."""
    total, n = 0.0, 0
    for r, f in zip(real, fake):
        for a, b in zip(r[:-1], f[:-1]):
            total, n = total + F.l1_loss(b, a.detach()), n + 1
    return total / n


def dab_loss(fake, real):
    """Compare the amount of BROWN (= HER2 protein), not the exact pixels.
      local : mean brown in 16x16 blocks, so a few pixels of misalignment do not matter
      hist  : sorted brown values = histogram matching, ignores position completely"""
    a, b = dab_map(fake), dab_map(real)
    local = F.l1_loss(F.avg_pool2d(a, 16), F.avg_pool2d(b, 16))
    a, b = F.avg_pool2d(a, 2).flatten(1), F.avg_pool2d(b, 2).flatten(1)
    hist = F.l1_loss(a.sort(dim=1).values, b.sort(dim=1).values)
    return local + hist


# -------------------------------------------------------------- validation
@torch.no_grad()
def validate(G, loader, device):
    G.eval()
    psnrs, ssims, dab_err = [], [], []
    for he, ihc, _ in loader:
        fake = G(he.to(device))[0]
        dab_err += (dab_map(fake).mean((1, 2, 3)).cpu() - dab_map(ihc).mean((1, 2, 3))).abs().tolist()
        for r, f in zip(to_uint8(ihc), to_uint8(fake)):
            p, s = psnr_ssim(r, f)
            psnrs.append(p)
            ssims.append(s)
    G.train()
    return float(np.mean(psnrs)), float(np.mean(ssims)), float(np.mean(dab_err))


@torch.no_grad()
def save_preview(G, data, device, path):
    """One validation image per HER2 class: H&E | generated | real"""
    from PIL import Image
    G.eval()
    rows = []
    ds = PairDataset(data, False)
    for c in range(4):
        idx = np.where(data["label"] == c)[0]
        if len(idx) == 0:
            continue
        he, ihc, _ = ds[int(idx[len(idx) // 2])]
        fake = G(he[None].to(device))[0]
        rows.append(np.concatenate([to_uint8(he[None])[0], to_uint8(fake)[0], to_uint8(ihc[None])[0]], 1))
    Image.fromarray(np.concatenate(rows, 0)).save(path)
    G.train()


def atomic_save(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=list(METHODS), required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--name", default=None, help="folder name, default = method")
    ap.add_argument("--set", nargs="*", default=[], help="override settings, e.g. lambda_dab=0")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--save_every", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = parse_overrides(dict(METHODS[args.method]), args.set)
    out = os.path.join(args.out, args.name or args.method)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "final.pt")):
        print(f"{out}/final.pt already exists - nothing to do. Use another --name to train again.")
        return
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | method {args.method} | {cfg}", flush=True)
    json.dump({"method": args.method, "cfg": cfg, **vars(args)},
              open(os.path.join(out, "config.json"), "w"), indent=2)

    train, val = load_split(args.data_root, "train"), load_split(args.data_root, "val")
    sampler = balanced_sampler(train["label"]) if cfg["balanced"] else None
    train_loader = DataLoader(PairDataset(train, True), args.batch_size, sampler=sampler,
                              shuffle=sampler is None, num_workers=args.workers,
                              pin_memory=device == "cuda", drop_last=True)
    val_loader = DataLoader(PairDataset(val, False), args.batch_size)

    G = build_generator(cfg).to(device)
    ms = cfg["multiscale_d"]
    D = (MultiScaleDiscriminator() if ms else PatchDiscriminator()).to(device)
    print(f"Parameters: G {sum(p.numel() for p in G.parameters()):,} | "
          f"D {sum(p.numel() for p in D.parameters()):,}", flush=True)
    opt_g = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))
    # constant learning rate in the first half, then linearly down to 0
    half = args.epochs // 2

    def decay(e):
        return 1.0 if e < half else max(0.0, (args.epochs - e) / max(1, args.epochs - half))
    sch_g = torch.optim.lr_scheduler.LambdaLR(opt_g, decay)
    sch_d = torch.optim.lr_scheduler.LambdaLR(opt_d, decay)
    cls_loss = nn.CrossEntropyLoss(label_smoothing=0.1)

    parts = {"G": G, "D": D, "opt_g": opt_g, "opt_d": opt_d, "sch_g": sch_g, "sch_d": sch_d}
    last, start, history = os.path.join(out, "last.pt"), 1, []
    if os.path.exists(last):
        ck = torch.load(last, map_location=device, weights_only=False)
        if ck["cfg"] != cfg or ck["epochs"] != args.epochs:
            raise SystemExit("last.pt was trained with other settings. Use another --name.")
        for k, p in parts.items():
            p.load_state_dict(ck[k])
        start, history = ck["epoch"] + 1, ck["history"]
        set_seed(args.seed + start)
        print(f"Resuming from epoch {start}", flush=True)

    for epoch in range(start, args.epochs + 1):
        t0, sums, n = time.time(), {}, 0
        for he, ihc, y in train_loader:
            he, ihc, y = he.to(device), ihc.to(device), y.to(device)
            fake, logits = G(he)

            # --- step 1: teach the discriminator to separate real from fake
            loss_d = 0.5 * (gan_loss(D(he, ihc), True, ms) + gan_loss(D(he, fake.detach()), False, ms))
            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            opt_d.step()

            # --- step 2: teach the generator to fool D and to match the real IHC
            D.requires_grad_(False)
            pred_fake = D(he, fake)
            L = {"adv": gan_loss(pred_fake, True, ms),
                 "l1": cfg["lambda_l1"] * F.l1_loss(fake, ihc)}
            if cfg["lambda_dab"] > 0:
                L["dab"] = cfg["lambda_dab"] * dab_loss(fake, ihc)
            if cfg["lambda_fm"] > 0:
                with torch.no_grad():
                    pred_real = D(he, ihc)
                L["fm"] = cfg["lambda_fm"] * feature_matching(pred_real, pred_fake)
            if cfg["lambda_cls"] > 0:
                L["cls"] = cfg["lambda_cls"] * cls_loss(logits, y)
            loss_g = sum(L.values())
            if not torch.isfinite(loss_g):
                raise RuntimeError(f"Loss is not finite at epoch {epoch}: { {k: float(v) for k, v in L.items()} }")
            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            opt_g.step()
            D.requires_grad_(True)

            for k, v in {"D": loss_d, **L}.items():
                sums[k] = sums.get(k, 0.0) + float(v.detach())
            n += 1
        sch_g.step()
        sch_d.step()

        row = {"epoch": epoch, **{k: round(v / n, 4) for k, v in sums.items()},
               "val_psnr": "", "val_ssim": "", "val_dab_err": ""}
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            p, s, d = validate(G, val_loader, device)
            row.update(val_psnr=round(p, 3), val_ssim=round(s, 4), val_dab_err=round(d, 4))
            save_preview(G, val, device, os.path.join(out, f"preview_ep{epoch:03d}.png"))
        history.append(row)
        with open(os.path.join(out, "history.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(history)
        print(f"{time.time() - t0:5.0f}s " + " ".join(f"{k}={v}" for k, v in row.items() if v != ""), flush=True)
        if epoch % args.save_every == 0 and epoch < args.epochs:
            atomic_save({**{k: p.state_dict() for k, p in parts.items()},
                         "epoch": epoch, "history": history, "cfg": cfg, "epochs": args.epochs}, last)

    # The LAST epoch is used for every method (fixed rule, no picking by test results).
    atomic_save({"G": G.state_dict(), "cfg": cfg, "method": args.method, "epochs": args.epochs},
                os.path.join(out, "final.pt"))
    if os.path.exists(last):
        os.remove(last)                             # frees several hundred MB of quota
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
