"""Satellite inputs, training-set standardisation and model fitting."""

import numpy as np
import torch
from release_io import DATA, open_raster
from common import (
    LEARNING_RATE,
    SAT_BATCH,
    SAT_EPOCHS,
    SEED,
    SatelliteUNet,
    class_weights,
    objective,
    reset_seed,
    save_model,
    transform,
)

SEASONS = ("spring", "summer", "autumn", "winter")
S1 = ("VV_dB", "VH_dB")
S2 = ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")


def sensor(row, code, channels, target):
    with open_raster(DATA / row[f"{code}_seasonal_10m"]) as ds:
        assert ds.shape == (25, 25) and (ds.crs, ds.transform) == target
        year = row[f"{code.lower()}_year"]
        names = ds.descriptions
        assert all(name.startswith(f"{year}-") for name in names)
        arr, masks = [], []
        for season in SEASONS:
            prefix = f"{year}-{season}:"
            bands = [names.index(prefix + k) + 1 for k in channels]
            values = ds.read(bands)
            valid = ds.read(names.index(prefix + "valid_month_count") + 1) > 0
            valid &= np.all(np.isfinite(values) & (values != ds.nodata), axis=0)
            arr.append(values)
            masks.append(valid)
    return np.concatenate(arr), np.stack(masks)


def read_patch(row):
    with open_raster(DATA / row["Mask_10m"]) as label, open_raster(DATA / row["AEF_10m"]) as src:
        target = (label.crs, label.transform)
        assert label.shape == src.shape == (25, 25) and (src.crs, src.transform) == target
        y = label.read(1)
        aef = src.read()
        assert src.descriptions == tuple(f"A{i:02d}" for i in range(64))
        good = np.all(np.isfinite(aef) & (aef != src.nodata), axis=0)
    s1, v1 = sensor(row, "S1", S1, target)
    s2, v2 = sensor(row, "S2", S2, target)
    support = good & v1.any(0) & v2.any(0)
    y[~support] = 255
    return {"AEF": aef, "S1": s1, "S2": s2, "AEF_mask": good[None], "S1_mask": v1, "S2_mask": v2}, y


def masks(features, name):
    group = features[name + "_mask"]
    return np.repeat(group, features[name].shape[1] // group.shape[1], axis=1)


def standardizers(features, target):
    result = {}
    for name in ("AEF", "S1", "S2"):
        data = features[name]
        valid = masks(features, name) & (target[:, None] != 255)
        count = valid.sum((0, 2, 3))
        assert (count > 0).all()
        mean = np.where(valid, data, 0).sum((0, 2, 3), dtype=np.float64) / count
        centered = data - mean[None, :, None, None]
        var = np.where(valid, centered**2, 0).sum((0, 2, 3), dtype=np.float64) / count
        result[name] = dict(mean=mean.tolist(), std=np.maximum(np.sqrt(var), 1e-6).tolist())
    return result


def prepare(features, stats):
    result = {}
    for name in ("AEF", "S1", "S2"):
        mean = np.asarray(stats[name]["mean"], dtype=np.float32)[None, :, None, None]
        std = np.asarray(stats[name]["std"], dtype=np.float32)[None, :, None, None]
        x = np.where(masks(features, name), (features[name] - mean) / std, 0)
        result[name] = (
            x
            if name == "AEF"
            else np.concatenate((x, features[name + "_mask"].astype(np.float32)), axis=1)
        )
    result["S1+S2"] = np.concatenate((result["S1"], result["S2"]), axis=1)
    return result


def train_one(country, name, image, target, stats, device):
    reset_seed()
    rng = np.random.default_rng(SEED)
    x = torch.from_numpy(image).to(device)
    y = torch.from_numpy(target.astype(np.int64)).to(device)
    model = SatelliteUNet(image.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    counts = np.bincount(target[target != 255], minlength=3)
    weights = class_weights(counts, device)
    history = []
    for epoch in range(1, SAT_EPOCHS + 1):
        model.train()
        order = rng.permutation(len(x))
        losses = []
        for start in range(0, len(x), SAT_BATCH):
            ids = order[start : start + SAT_BATCH]
            rotation, flip = int(rng.integers(4)), bool(rng.integers(2))
            inp = transform(x[ids], rotation, flip)
            label = transform(y[ids], rotation, flip)
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model(inp), label, weights)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss {country} {name} {epoch}")
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        score = float(torch.stack(losses).mean())
        history.append(dict(epoch=epoch, loss=score))
        if epoch % 12 == 0:
            print(country, name, epoch, round(score, 5), flush=True)
    save_model(
        country,
        name,
        model,
        dict(
            channels=image.shape[1],
            stats=stats,
            class_pixels=counts.tolist(),
            class_weights=weights.cpu().tolist(),
            train_patches=len(x),
            epochs=SAT_EPOCHS,
            history=history,
            decision="argmax",
        ),
    )
