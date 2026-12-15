import argparse, json
import numpy as np
import torch
import prepare_windows as pw
import airborne_budget as trainer
from settings import split
import common
from release_io import OUT as ROOT, BASE


def launch(c, action):
    tr = [r for r in split()[0] if c == "pooled" or r["country"] == c]
    m = [
        {k: (v if k in ["country", "patch_id"] else int(v)) for k, v in r.items()}
        for r in common.read_csv(BASE / "benchmark" / "windows.csv")
        if c == "pooled" or r["country"] == c
    ]
    for i, row in enumerate(m):
        row["window"] = i
    assert {r["patch_id"] for r in tr} == {r["patch_id"] for r in m}
    cache = ROOT / "window_cache" / c
    meta_path = ROOT / "checkpoints" / c / "fine_training.json"
    if action == "prep":
        pw.prepare(tr, m, c)
        return
    if not (cache / "complete.txt").is_file():
        raise RuntimeError("Run the prep step first.")
    meta = json.loads(meta_path.read_text())
    arrays = {
        k: np.load(cache / (k + ".npy"), mmap_mode="r")
        for k in ("rgb", "valid", "chm", "y", "y_native")
    }
    assert all(len(a) == meta["windows"] for a in arrays.values())
    device = common.runtime()
    for ns in [["CHM", "RGB+CHM"], ["RGB"]]:
        trainer.train_group(ns, arrays, meta, device, c)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prep", "train"])
    p.add_argument("countries", nargs="+", choices=["america", "france", "pooled"])
    args = p.parse_args()
    for c in args.countries:
        launch(c, args.action)
