"""Apply all 21 final checkpoints on the held-out patches."""

import common, satellite, fine_data, fine_train, native_rgb, predict
from settings import weight, split, INPUTS
from release_io import OUT as ROOT, DATA
from train_satellite import get_features
from release_io import open_raster
import numpy as np
import torch


def paired_support(row):
    with open_raster(DATA / row["paired_valid_mask_1m"]) as ds:
        return (ds.read(1).reshape(25, 10, 25, 10) == 1).sum(axis=(1, 3)) >= 95


def target_for(test):
    feats, y = get_features(test)
    keep = np.stack([paired_support(r) for r in test])
    target = np.where(keep, y, 255).astype("uint8")
    expected = [int(r["all_inputs_valid_pixels_10m"]) for r in test]
    if not np.array_equal((target != 255).sum((1, 2)), expected):
        raise ValueError("Common support differs from patch_index.csv")
    return feats, target


def atomic_npz(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    with temp.open("wb") as f:
        np.savez_compressed(f, **data)
    temp.replace(path)


@torch.inference_mode()
def main():
    missing = [
        str(weight(c, n))
        for c in ("america", "france", "pooled")
        for n in INPUTS
        if not weight(c, n).is_file()
    ]
    if missing:
        raise FileNotFoundError(missing[0])
    device = common.runtime()
    _, test = split()
    feats, target = target_for(test)
    ids = np.array([r["patch_id"] for r in test])
    atomic_npz(ROOT / "predictions/reference.npz", ids=ids, target=target)
    for c in ("america", "france", "pooled"):
        path = ROOT / "predictions" / (c + ".npz")
        preds = {}
        norms = {}
        models = {}
        for n in INPUTS:
            state = torch.load(weight(c, n), map_location="cpu", weights_only=True)
            meta = state["meta"]
            assert meta["decision"] == "argmax" and len(meta["history"]) == (
                36 if n in common.SAT_MODELS else 24
            )
            model = (
                common.SatelliteUNet(meta["channels"])
                if n in common.SAT_MODELS
                else native_rgb.NativeRGBUNet() if n == "RGB" else common.FineUNet(n)
            )
            model.load_state_dict(state["model"])
            model = model.to(device).eval()
            if n in common.SAT_MODELS:
                x = satellite.prepare(feats, meta["stats"])[n]
                a = np.concatenate(
                    [
                        model(torch.from_numpy(x[i : i + 24]).to(device)).argmax(1).cpu().numpy()
                        for i in range(0, len(test), 24)
                    ]
                )
                preds[n] = np.where(target != 255, a, 255).astype("uint8")
            else:
                norms[n] = meta["stats"]
                models[n] = model.to(memory_format=torch.channels_last)
                preds[n] = np.full_like(target, 255)
        for i, r in enumerate(test):
            img, valid, h, y1 = fine_data.complete_patch(r)
            with open_raster(DATA / r["Mask_0p1m"]) as ds:
                valid_native = torch.as_tensor(valid & (ds.read(1) != 255), device=device)
            for n in ("CHM", "RGB+CHM", "RGB"):
                rgb, chm = fine_train.normalize(img[None], valid[None], h[None], norms[n], device)
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = models[n](rgb) if n == "RGB" else models[n](rgb, chm)
                p = logits.float().softmax(1)
                del logits
                if n == "RGB":
                    m1, ok1 = native_rgb.pooled(p, valid_native)
                    m10, ok = native_rgb.pooled(
                        m1, ok1 & torch.as_tensor(y1 != 255, device=device)[None, None]
                    )
                    assert np.all((target[i] == 255) | ok[0, 0].cpu().numpy())
                    pred = m10[0].argmax(0).cpu().numpy()
                else:
                    a, t = predict.pooled_10m(p[0].cpu().numpy(), y1, target[i])
                    assert np.array_equal(t, target[i])
                    pred = a.argmax(0)
                preds[n][i] = np.where(target[i] != 255, pred, 255)
                del p
            if i % 64 == 63:
                print("Inferred", c, i + 1, flush=True)
        atomic_npz(path, ids=np.array(ids), **{common.key_name(n): a for n, a in preds.items()})


if __name__ == "__main__":
    main()
