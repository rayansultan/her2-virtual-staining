"""
check_setup.py - run this ONCE on the login node before any job.
Checks libraries and data, and downloads the ResNet-18 weights (45 MB), because the
compute nodes may have no internet.
"""
import sys
import hashlib
import os
from collections import defaultdict

ok = True
for lib in ("torch", "torchvision", "skimage", "sklearn", "scipy", "matplotlib", "PIL"):
    try:
        print(f"  {lib:12s} {__import__(lib).__version__}")
    except ImportError:
        ok = False
        print(f"  {lib:12s} MISSING")
if not ok:
    sys.exit("Install the missing libraries first (see README).")

from common import list_split, label_from_name, CLASSES

root = sys.argv[1]
expected = {"train": 3396, "val": 500, "test": 977}
seen = defaultdict(set)
for split, n in expected.items():
    names = list_split(root, split)
    labels = [label_from_name(x) for x in names]
    print(f"{split:5s}: {len(names)} pairs {'OK' if len(names) == n else f'<-- expected {n}'} | "
          + ", ".join(f"HER2 {c}: {labels.count(i)}" for i, c in enumerate(CLASSES)))
    for stain in ("HE", "IHC"):
        for x in names:
            with open(os.path.join(root, split, stain, x), "rb") as f:
                seen[hashlib.md5(f.read()).hexdigest()].add(split)
shared = sum(len(s) > 1 for s in seen.values())
print(f"Identical images shared between splits: {shared} {'OK' if shared == 0 else '<-- PROBLEM, tell Claude'}")

from torchvision.models import resnet18, ResNet18_Weights
resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
print("ResNet-18 weights are ready.\nALL READY. Next: bash submit_all.sh")
