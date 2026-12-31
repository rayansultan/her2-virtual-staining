"""
common.py - things every other script needs:
  1. reading the BCI pairs            (load_split, PairDataset)
  2. classical stain separation       (rgb_to_hed)   <- classical image processing
  3. image quality metrics            (psnr_ssim)
"""
import os
import re
import csv
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

CLASSES = ["0", "1+", "2+", "3+"]
LABEL_RE = re.compile(r"_([0-3])\+?\.(png|jpg|jpeg|tif|tiff)$", re.IGNORECASE)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------- 1. data
def label_from_name(name):
    """'00628_train_2+.png' -> 2. The HER2 score is written in the file name."""
    m = LABEL_RE.search(name)
    if m is None:
        raise ValueError(f"No HER2 score found in file name: {name}")
    return int(m.group(1))


def list_split(root, split):
    """File names that exist in BOTH HE/ and IHC/ of this split."""
    he = {f for f in os.listdir(os.path.join(root, split, "HE")) if LABEL_RE.search(f)}
    ihc = {f for f in os.listdir(os.path.join(root, split, "IHC")) if LABEL_RE.search(f)}
    if he != ihc:
        print(f"WARNING [{split}]: {len(he ^ ihc)} files have no partner and are skipped", flush=True)
    names = sorted(he & ihc)
    if not names:
        raise RuntimeError(f"No HE/IHC pairs found in {os.path.join(root, split)}")
    return names


def _read(path, size):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((size, size), Image.BICUBIC), dtype=np.uint8)


def load_split(root, split, size=256, workers=8):
    """Read the whole split into RAM once (about 1.3 GB for train at 256x256).
    Nothing is written to disk, because the disk quota on the cluster is nearly full."""
    names = list_split(root, split)
    out = {}
    with ThreadPoolExecutor(workers) as pool:
        for stain in ("HE", "IHC"):
            paths = [os.path.join(root, split, stain, n) for n in names]
            out[stain] = np.stack(list(pool.map(lambda p: _read(p, size), paths)))
    labels = np.array([label_from_name(n) for n in names])
    counts = {c: int((labels == i).sum()) for i, c in enumerate(CLASSES)}
    print(f"[{split}] {len(names)} pairs, per class: {counts}", flush=True)
    return {"names": names, "HE": out["HE"], "IHC": out["IHC"], "label": labels}


def to_tensor(img):
    """uint8 HxWx3 (0..255) -> float 3xHxW in [-1, 1]"""
    return torch.from_numpy(img.astype(np.float32).transpose(2, 0, 1) / 127.5 - 1.0)


def to_uint8(t):
    """float Bx3xHxW in [-1, 1] -> uint8 BxHxWx3"""
    x = ((t.detach().float().cpu().clamp(-1, 1) + 1) * 127.5).round().byte()
    return x.permute(0, 2, 3, 1).numpy()


class PairDataset(Dataset):
    """Returns (H&E, IHC, HER2 label). Tissue has no 'up' direction, so flips and
    90-degree rotations are safe augmentations. BOTH images get the same transform."""

    def __init__(self, data, augment):
        self.d, self.augment = data, augment

    def __len__(self):
        return len(self.d["label"])

    def __getitem__(self, i):
        he, ihc = self.d["HE"][i], self.d["IHC"][i]
        if self.augment:
            k = random.randint(0, 3)
            he, ihc = np.rot90(he, k), np.rot90(ihc, k)
            if random.random() < 0.5:
                he, ihc = he[:, ::-1], ihc[:, ::-1]
        return to_tensor(he), to_tensor(ihc), int(self.d["label"][i])


def balanced_sampler(labels, generator=None):
    """Show rare classes more often. Weight = 1/sqrt(count): a compromise, because full
    balancing (1/count) would repeat the few HER2-0 images too many times."""
    counts = np.bincount(labels, minlength=4).clip(min=1)
    w = 1.0 / np.sqrt(counts[labels])
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(labels),
                                 replacement=True, generator=generator)


# ------------------------------------------- 2. classical stain separation
# Colour deconvolution (Ruifrok & Johnston, 2001). Each row says how much a stain
# absorbs Red, Green and Blue light.
_RGB_FROM_HED = np.array([[0.65, 0.70, 0.29],    # Hematoxylin (blue, nuclei)
                          [0.07, 0.99, 0.11],    # Eosin       (pink, cytoplasm)
                          [0.27, 0.57, 0.78]])   # DAB         (brown, HER2 protein)
_RGB_FROM_HED = _RGB_FROM_HED / np.linalg.norm(_RGB_FROM_HED, axis=1, keepdims=True)
_HED_FROM_RGB = torch.tensor(np.linalg.inv(_RGB_FROM_HED), dtype=torch.float32)


def rgb_to_hed(x):
    """Bx3xHxW in [-1, 1] -> Bx3xHxW stain amounts (channel 0 = H, 1 = E, 2 = DAB).
    Step 1: Beer-Lambert law, optical density OD = -log10(I / I_white).
    Step 2: OD is a linear mix of the stains, so multiply by the inverse matrix.
    Written in PyTorch so that gradients can flow through it when used as a loss."""
    rgb = (x.float() + 1) * 127.5
    od = -torch.log10((rgb.clamp(0, 255) + 1) / 256)
    hed = torch.einsum("bchw,cs->bshw", od, _HED_FROM_RGB.to(x.device))
    return hed.clamp(min=0)


def dab_map(x):
    return rgb_to_hed(x)[:, 2:3]


# -------------------------------------------------------------- 3. metrics
def psnr_ssim(real_u8, fake_u8):
    return (peak_signal_noise_ratio(real_u8, fake_u8, data_range=255),
            structural_similarity(real_u8, fake_u8, channel_axis=2, data_range=255))


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
