"""Shared data, U-Net architecture, and training objective."""

import csv
import json
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from release_io import OUT

COUNTRIES = ("america", "france")
SEED = 42
SAT_EPOCHS = 36
FINE_EPOCHS = 24
SAT_BATCH = 24
FINE_BATCH = 6
FINE_WINDOW = 96
LEARNING_RATE = 0.001
SAT_MODELS = ("AEF", "S1", "S2", "S1+S2")
FINE_MODELS = ("RGB", "CHM", "RGB+CHM")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def write_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_text(
        json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    temp.replace(path)


def reset_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def runtime():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU environment is unavailable")
    return torch.device("cuda")


def key_name(name):
    return name.replace("+", "_plus_")


def checkpoint_path(country, model):
    return OUT / "checkpoints" / country / f"{key_name(model)}.pt"


def save_model(country, model_name, model, meta):
    path = checkpoint_path(country, model_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    torch.save({"model": model.state_dict(), "meta": meta}, tmp)
    tmp.replace(path)


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.GroupNorm(4, cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.GroupNorm(4, cout),
        nn.ReLU(inplace=True),
    )


class UNetBody(nn.Module):
    def __init__(self):
        super().__init__()
        widths = (16, 32, 48, 64)
        self.encoder = nn.ModuleList(conv_block(i, o) for i, o in zip((16, *widths), widths))
        self.up = nn.ModuleList(
            nn.ConvTranspose2d(i, o, 2, stride=2) for i, o in zip(widths[:0:-1], widths[-2::-1])
        )
        self.decode = nn.ModuleList(conv_block(2 * w, w) for w in widths[-2::-1])
        self.head = nn.Conv2d(16, 3, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        if h % 8 or w % 8:
            x = F.pad(x, (0, (-w) % 8, 0, (-h) % 8), mode="replicate")
        skips = []
        for i, encoder in enumerate(self.encoder):
            x = encoder(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        for up, decoder, skip in zip(self.up, self.decode, reversed(skips[:-1])):
            x = decoder(torch.cat((up(x), skip), dim=1))
        return self.head(x)[..., :h, :w]


class SatelliteUNet(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.adapter = nn.Conv2d(channels, 16, 1)
        self.body = UNetBody()

    def forward(self, x):
        return self.body(self.adapter(x))


class FineUNet(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.rgb = (
            nn.Sequential(
                nn.Conv2d(3, 8, 2, stride=2), nn.ReLU(inplace=True), nn.Conv2d(8, 16, 5, stride=5)
            )
            if mode != "CHM"
            else None
        )
        self.chm = nn.Conv2d(1, 16, 1) if mode != "RGB" else None
        self.fusion = nn.Conv2d(32, 16, 1) if mode == "RGB+CHM" else None
        self.body = UNetBody()

    def forward(self, rgb, chm):
        rgb_features = self.rgb(rgb) if self.rgb is not None else None
        chm_features = self.chm(chm) if self.chm is not None else None
        if self.fusion is not None:
            feature = self.fusion(torch.cat((rgb_features, chm_features), dim=1))
        else:
            feature = rgb_features if self.chm is None else chm_features
        return self.body(feature)


def class_weights(counts, device):
    f = np.asarray(counts, dtype=np.float64)
    w = np.clip(np.sqrt(f.max() / np.maximum(f, 1)), 1, 8)
    return torch.tensor(w, dtype=torch.float32, device=device)


def objective(logits, label, weights):
    valid = label != 255
    logits = logits.float()
    ce = F.cross_entropy(logits, label, ignore_index=255, weight=weights)
    probability = logits.softmax(1) * valid[:, None]
    ref = F.one_hot(label.masked_fill(~valid, 0), 3).permute(0, 3, 1, 2) * valid[:, None]
    numerator = 2 * (probability * ref).sum((0, 2, 3))
    denominator = (probability + ref).sum((0, 2, 3))
    dice = ((numerator + 1e-5) / (denominator + 1e-5)).mean()
    return 0.5 * ce + 0.5 * (1 - dice)


def transform(x, rotation, flip):
    x = torch.rot90(x, rotation, (-2, -1))
    return torch.flip(x, (-1,)) if flip else x
