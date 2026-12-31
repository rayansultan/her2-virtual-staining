"""
classical.py - judge number 2: HER2 scoring with CLASSICAL image processing only.
No deep learning: every step is a formula that can be explained on one slide.

  IHC image
   -> colour deconvolution             DAB (brown) map and Hematoxylin (blue) map
   -> Gaussian smoothing + Otsu        brown mask with an automatic threshold
   -> morphological opening            removes tiny noisy dots
   -> measurements                     how much brown, how strong, how many regions
   -> texture (LBP, GLCM)              is the brown smooth or membrane-like
   -> SVM                              0 / 1+ / 2+ / 3+
"""
import numpy as np
import torch
from scipy import ndimage as ndi
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from skimage.filters import threshold_otsu
from sklearn.metrics import cohen_kappa_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import rgb_to_hed, to_tensor


def stain_maps(img_u8):
    hed = rgb_to_hed(to_tensor(np.ascontiguousarray(img_u8))[None])[0].numpy()
    return hed[0], hed[2]                           # Hematoxylin, DAB


class ClassicalJudge:
    def fit_thresholds(self, images):
        """Weak / moderate / strong brown limits, taken from the TRAINING images."""
        rng = np.random.default_rng(0)
        pick = rng.choice(len(images), min(300, len(images)), replace=False)
        vals = np.concatenate([stain_maps(images[i])[1][::4, ::4].ravel() for i in pick])
        self.levels = np.percentile(vals, [50, 75, 90, 97])
        self.top = float(np.percentile(vals, 99.5)) + 1e-6

    def mask(self, dab):
        smooth = ndi.gaussian_filter(dab, 1.0)
        # Otsu always splits an image in two, even if it has no brown at all. So the
        # threshold may not go below the median brown level of the training set.
        t = max(threshold_otsu(smooth) if smooth.max() > smooth.min() else 0.0, self.levels[0])
        return ndi.binary_opening(smooth > t, np.ones((3, 3)))

    def features(self, img):
        h, dab = stain_maps(img)
        m = self.mask(dab)
        n_regions = ndi.label(m)[1]
        f = [dab.mean(), dab.std(), h.mean(), h.std(), dab.mean() / (h.mean() + 1e-6)]
        f += list(np.percentile(dab, [10, 25, 50, 75, 90, 99]))
        f += [(dab > t).mean() for t in self.levels]          # % of area above each level
        f += [m.mean(), dab[m].mean() if m.any() else 0.0, np.log1p(n_regions)]
        q = np.clip(dab / self.top * 31, 0, 31).astype(np.uint8)   # 32 grey levels
        lbp = local_binary_pattern(q, 8, 1, method="uniform")
        f += list(np.histogram(lbp, bins=10, range=(0, 10), density=True)[0])
        g = graycomatrix(q, [1, 4], [0, np.pi / 2], levels=32, symmetric=True, normed=True)
        for prop in ("contrast", "homogeneity", "energy", "correlation"):
            f += list(graycoprops(g, prop).mean(axis=1))
        return np.nan_to_num(np.array(f, dtype=np.float64))

    def transform(self, images):
        return np.stack([self.features(i) for i in images])

    def fit(self, train, val):
        self.fit_thresholds(train["IHC"])
        Xt, Xv = self.transform(train["IHC"]), self.transform(val["IHC"])
        best = -2
        for C in (0.3, 1, 3, 10, 30):
            for gamma in ("scale", 0.01, 0.1):      # settings are chosen on VAL, never on test
                clf = make_pipeline(StandardScaler(),
                                    SVC(C=C, gamma=gamma, class_weight="balanced"))
                clf.fit(Xt, train["label"])
                k = cohen_kappa_score(val["label"], clf.predict(Xv), weights="quadratic", labels=range(4))
                k = -1 if np.isnan(k) else k
                if k > best:
                    best, self.clf, self.params = k, clf, (C, gamma)
        print(f"Classical judge: best C, gamma = {self.params}, val weighted kappa = {best:.3f}", flush=True)
        return self

    def predict(self, images):
        return self.clf.predict(self.transform(images))
