"""
train_judges.py - trains the two "automatic readers" on REAL IHC images only.
  judge 1: ResNet-18 (ImageNet weights) with class-weighted loss      -> judge_cnn.pt
  judge 2: classical image processing + SVM (classical.py)            -> judge_classical.pkl
They never see a generated image during training, so they are neutral referees.
Optional: --stain HE trains the CNN directly on H&E (extra comparison).
"""
import os
import copy
import pickle
import argparse

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import cohen_kappa_score, accuracy_score
from torch.utils.data import DataLoader
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.transforms.functional import gaussian_blur

from classical import ClassicalJudge
from common import set_seed, load_split, PairDataset

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Judge(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        self.net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.net.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, 4))

    def forward(self, x):                           # x in [-1, 1]
        return self.net(((x + 1) / 2 - MEAN.to(x.device)) / STD.to(x.device))


@torch.no_grad()
def predict(model, x_all, device, bs=64):
    model.eval()
    return np.concatenate([model(x.to(device)).argmax(1).cpu().numpy() for x in x_all.split(bs)])


def stack(images):
    return torch.from_numpy(images.astype(np.float32).transpose(0, 3, 1, 2) / 127.5 - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out", default="runs/judges")
    ap.add_argument("--stain", choices=["IHC", "HE"], default="IHC")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no_pretrained", action="store_true", help="only for quick tests")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device, flush=True)
    train, val = load_split(args.data_root, "train"), load_split(args.data_root, "val")

    model = Judge(not args.no_pretrained).to(device)
    counts = np.bincount(train["label"], minlength=4).clip(min=1)
    weights = torch.tensor(len(train["label"]) / (4 * counts), dtype=torch.float32, device=device)
    print("Class weights:", [round(float(w), 2) for w in weights], flush=True)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    loader = DataLoader(PairDataset(train, True), args.batch_size, shuffle=True,
                        num_workers=args.workers, drop_last=True)
    xv = stack(val[args.stain])

    best, best_state = -2, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for he, ihc, y in loader:
            x = (ihc if args.stain == "IHC" else he).to(device)
            if torch.rand(1).item() < 0.3:          # light blur: judge should not depend on sharpness
                x = gaussian_blur(x, 5, float(torch.empty(1).uniform_(0.3, 1.5)))
            loss = loss_fn(model(x), y.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item()
        sch.step()
        p = predict(model, xv, device)
        k = cohen_kappa_score(val["label"], p, weights="quadratic", labels=range(4))
        k = -1.0 if np.isnan(k) else k
        print(f"epoch {epoch:02d} loss {total / len(loader):.4f} "
              f"val acc {accuracy_score(val['label'], p):.3f} val kappa {k:.3f}", flush=True)
        if k > best:                                # best epoch is chosen on VAL
            best, best_state = k, copy.deepcopy(model.state_dict())
    torch.save({"model": best_state, "stain": args.stain, "val_kappa": float(best)},
               os.path.join(args.out, f"judge_cnn{'' if args.stain == 'IHC' else '_HE'}.pt"))
    print(f"CNN judge saved, best val weighted kappa = {best:.3f}", flush=True)

    if args.stain == "IHC":
        judge = ClassicalJudge().fit(train, val)
        with open(os.path.join(args.out, "judge_classical.pkl"), "wb") as f:
            pickle.dump(judge, f)
        print("Classical judge saved.", flush=True)


if __name__ == "__main__":
    main()
