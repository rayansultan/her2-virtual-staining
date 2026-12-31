"""
models.py - the networks.
  UNetGenerator     H&E -> IHC. Options turn the basic pix2pix U-Net into methods 2 and 3.
  PatchDiscriminator        judges small patches as real / fake (basic pix2pix)
  MultiScaleDiscriminator   two PatchGANs: one sees details, one sees the big picture
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

from common import rgb_to_hed


class Down(nn.Module):
    """Halve the image size, learn more channels."""
    def __init__(self, i, o, norm=True):
        super().__init__()
        layers = [nn.Conv2d(i, o, 4, 2, 1, bias=not norm)]
        if norm:
            layers.append(nn.BatchNorm2d(o))
        layers.append(nn.LeakyReLU(0.2))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Up(nn.Module):
    """Double the image size.
    'deconv' = original pix2pix (can leave checkerboard / grid artifacts).
    'resize' = enlarge first, then a normal convolution (no grid)."""
    def __init__(self, i, o, mode, dropout=False):
        super().__init__()
        if mode == "deconv":
            layers = [nn.ConvTranspose2d(i, o, 4, 2, 1, bias=False)]
        else:
            layers = [nn.Upsample(scale_factor=2, mode="nearest"),
                      nn.Conv2d(i, o, 3, 1, 1, bias=False)]
        layers += [nn.BatchNorm2d(o)]
        if dropout:
            layers += [nn.Dropout(0.5)]
        layers += [nn.ReLU()]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class UNetGenerator(nn.Module):
    def __init__(self, up_mode="deconv", stain_input=False, class_head=False, base=64):
        super().__init__()
        self.stain_input, self.class_head = stain_input, class_head
        ch = [base, base * 2, base * 4, base * 8, base * 8, base * 8, base * 8, base * 8]
        in_ch = 5 if stain_input else 3            # RGB, or RGB + H map + E map
        self.downs = nn.ModuleList()
        prev = in_ch
        for k, c in enumerate(ch):
            # no BatchNorm on the first layer and on the 1x1 bottleneck
            self.downs.append(Down(prev, c, norm=(0 < k < len(ch) - 1)))
            prev = c
        self.ups = nn.ModuleList()
        dec = ch[-2::-1]                            # 512,512,512,512,256,128,64
        for k, c in enumerate(dec):
            i = ch[-1] if k == 0 else dec[k - 1] * 2   # *2 because of the skip connection
            self.ups.append(Up(i, c, up_mode, dropout=k < 3))
        if up_mode == "deconv":
            self.out = nn.Sequential(nn.ConvTranspose2d(base * 2, 3, 4, 2, 1), nn.Tanh())
        else:
            self.out = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                                     nn.Conv2d(base * 2, 3, 3, 1, 1), nn.Tanh())
        if class_head:
            # guess the HER2 score from the 8x8 feature map ...
            self.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(ch[4], 4))
            # ... and let the guess scale/shift the decoder features (FiLM)
            self.film = nn.ModuleList([nn.Linear(4, 2 * c) for c in dec])
        self.apply(init_weights)
        if class_head:
            for m in self.film:                     # start as "no effect"
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, he):
        """Returns (fake IHC, HER2 logits or None). Only H&E is needed as input."""
        x = he
        if self.stain_input:
            hed = rgb_to_hed(he)
            x = torch.cat([he, hed[:, :2] * 2 - 1], dim=1)
        skips = []
        for d in self.downs:
            x = d(x)
            skips.append(x)
        logits = probs = None
        if self.class_head:
            logits = self.classifier(skips[4].mean(dim=(2, 3)))
            probs = logits.softmax(dim=1)
        for k, up in enumerate(self.ups):
            x = up(x)
            if self.class_head:
                scale, shift = self.film[k](probs)[:, :, None, None].chunk(2, dim=1)
                x = x * (1 + scale) + shift
            x = torch.cat([x, skips[-2 - k]], dim=1)
        return self.out(x), logits


class PatchDiscriminator(nn.Module):
    """70x70 PatchGAN. Input: H&E and IHC stacked together (6 channels).
    Returns the list of all layer outputs; the last one is the real/fake map."""
    def __init__(self, base=64, use_sn=False):
        super().__init__()
        sn = spectral_norm if use_sn else (lambda m: m)

        def block(i, o, stride, norm):
            layers = [sn(nn.Conv2d(i, o, 4, stride, 1, bias=not norm))]
            if norm:
                layers.append(nn.BatchNorm2d(o))
            return nn.Sequential(*layers, nn.LeakyReLU(0.2))

        n = not use_sn                              # spectral norm replaces BatchNorm
        self.layers = nn.ModuleList([
            block(6, base, 2, False),
            block(base, base * 2, 2, n),
            block(base * 2, base * 4, 2, n),
            block(base * 4, base * 8, 1, n),
            sn(nn.Conv2d(base * 8, 1, 4, 1, 1)),
        ])
        if not use_sn:
            self.apply(init_weights)

    def forward(self, he, ihc):
        x = torch.cat([he, ihc], dim=1)
        feats = []
        for l in self.layers:
            x = l(x)
            feats.append(x)
        return feats


class MultiScaleDiscriminator(nn.Module):
    def __init__(self, scales=2, base=64):
        super().__init__()
        self.ds = nn.ModuleList([PatchDiscriminator(base, use_sn=True) for _ in range(scales)])

    def forward(self, he, ihc):
        out = []
        for d in self.ds:
            out.append(d(he, ihc))
            he, ihc = F.avg_pool2d(he, 2), F.avg_pool2d(ihc, 2)
        return out                                  # list of feature lists


def init_weights(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)
