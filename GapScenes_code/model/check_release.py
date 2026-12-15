"""Verify release geometry, labels, nested validity masks and the test reference."""

import argparse
import math
from itertools import combinations
import numpy as np
from affine import Affine
from release_io import DATA, BASE, records, open_raster

SIZE = {
    "Mask_10m": (1, 25),
    "AEF_10m": (64, 25),
    "S1_seasonal_10m": (20, 25),
    "S2_seasonal_10m": (48, 25),
    "paired_valid_mask_1m": (1, 250),
    "Mask_1m": (1, 250),
    "CHM_1m": (1, 250),
    "RGB_0p1m": (3, 2500),
    "Mask_0p1m": (1, 2500),
}


def check_splits(rows):
    blocks = {}
    for r in rows:
        x = round(float(r["xmin"]) - (float(r["xmax"]) - float(r["xmin"])) * (int(r["col"]) - 1), 5)
        y = round(float(r["ymax"]) + (float(r["ymax"]) - float(r["ymin"])) * (int(r["row"]) - 1), 5)
        key = (r["split"], r["site"], r["epsg"], x, y)
        if blocks.setdefault(r["tile_id"], key) != key:
            raise ValueError(r["tile_id"])
    for (s1, a, c1, x, y), (s2, b, c2, u, v) in combinations(blocks.values(), 2):
        if a != b or s1 == s2:
            continue
        if (
            c1 != c2
            or math.hypot(max(0, abs(x - u) - 1000), max(0, abs(y - v) - 1000)) < 1000 - 0.01
        ):
            raise ValueError(("Check split distance", a, x, y, u, v))
    print(len(blocks), "parent tiles, consistent split assignments and within-site separation")


def inspect(r, full):
    a = {}
    for k, (bands, width) in SIZE.items():
        if not full and width > 25 and k != "paired_valid_mask_1m":
            continue
        with open_raster(DATA / r[k]) as src:
            grid = Affine(
                (float(r["xmax"]) - float(r["xmin"])) / width,
                0,
                float(r["xmin"]),
                0,
                (float(r["ymin"]) - float(r["ymax"])) / width,
                float(r["ymax"]),
            )
            if (
                src.count != bands
                or src.shape != (width, width)
                or not src.transform.almost_equals(grid, precision=1e-6)
                or src.crs.to_epsg() != int(r["epsg"])
            ):
                raise ValueError((r["patch_id"], k, "grid"))
            if k == "RGB_0p1m":
                arr = src.dataset_mask() > 0
            elif k.startswith("Mask_"):
                arr = src.read(1)
                if not np.isin(arr, [0, 1, 2, 255]).all():
                    raise ValueError((r["patch_id"], k, "class"))
            elif k == "paired_valid_mask_1m":
                arr = src.read(1) == 1
            elif k == "CHM_1m":
                vals = src.read(1)
                arr = np.isfinite(vals) & (vals != src.nodata)
            elif k == "AEF_10m":
                vals = src.read()
                arr = (np.isfinite(vals) & (vals != src.nodata)).all(axis=0)
            else:
                vals = src.read().reshape(4, -1, 25, 25)
                inputs = vals[:, : 2 if k.startswith("S1") else 10]
                arr = (
                    (vals[:, -1] > 0) & (np.isfinite(inputs) & (inputs != src.nodata)).all(axis=1)
                ).any(axis=0)
            a[k] = arr
    paired = a["paired_valid_mask_1m"]
    if full:
        fine = a["RGB_0p1m"] & (a["Mask_0p1m"] != 255)
        count = fine.reshape(250, 10, 250, 10).sum((1, 3))
        actual = a["CHM_1m"] & (a["Mask_1m"] != 255) & (count >= 95)
        if not np.array_equal(paired, actual):
            raise ValueError((r["patch_id"], "paired mask", int((paired != actual).sum())))
    valid = (
        (paired.reshape(25, 10, 25, 10).sum((1, 3)) >= 95)
        & a["AEF_10m"]
        & a["S1_seasonal_10m"]
        & a["S2_seasonal_10m"]
    )
    y = np.where(valid, a["Mask_10m"], 255)
    stats = {
        "paired_valid_pixels_1m": paired.sum(),
        "all_inputs_valid_pixels_10m": (y != 255).sum(),
    }
    for g in ("10m", "0p1m") if full else ("10m",):
        stats["gap_label_" + g] = (a["Mask_" + g] == 1).sum()
        stats["valid_label_" + g] = (a["Mask_" + g] != 255).sum()
    for field, n in stats.items():
        if n != int(r[field]):
            raise ValueError((r["patch_id"], field, n, r[field]))
    return y


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["train", "test", "all"], default="test")
    p.add_argument(
        "--full", action="store_true", help="Read all nine rasters and recompute paired masks."
    )
    p.add_argument("--limit", type=int, help="Check only the first N selected patches.")
    args = p.parse_args()
    rows = records()
    check_splits(rows)
    selected = [r for r in rows if args.split == "all" or r["split"] == args.split][: args.limit]
    with np.load(BASE / "benchmark/predictions/reference.npz", allow_pickle=False) as z:
        ref = dict(zip(z["ids"], z["target"]))
    eligible = 0
    for i, r in enumerate(selected, 1):
        y = inspect(r, args.full)
        if r["split"] == "test" and not np.array_equal(y, ref[r["patch_id"]]):
            raise ValueError((r["patch_id"], "benchmark reference differs"))
        eligible += int((y != 255).sum())
        if i % 50 == 0:
            print("Checked", i, flush=True)
    print("Verified", len(selected), "patches and", eligible, "eligible pixels")


if __name__ == "__main__":
    main()
