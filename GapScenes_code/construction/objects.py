"""Select complete gaps on a parent tile using reviewed polygons and label grids."""

import argparse
import csv
from pathlib import Path

import rasterio
from rasterio.features import shapes
import shapely
from shapely.geometry import shape
from patches import matches_grid, read_vectors, prepare_geometry, polygon_parts, selected


def connected(parts):
    # Include point contacts, which a simple polygon dissolve can leave separate.
    if not parts:
        return []
    parent = list(range(len(parts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    left, right = shapely.STRtree(parts).query(parts, predicate="intersects")
    for i, j in zip(left, right):
        if i < j:
            parent[find(j)] = find(i)
    groups = {}
    for i, part in enumerate(parts):
        groups.setdefault(find(i), []).append(part)
    return [shapely.union_all(g) for g in groups.values()]


def retain(gaps, extent, invalid):
    result = []
    for gap in connected(polygon_parts(gaps)):
        if gap.area < 1 or gap.distance(extent.boundary) < 1e-6:
            continue
        if any(gap.intersection(mask).area > 1e-6 for mask in invalid):
            continue
        result.append(gap)
    return result


def run(args):

    rows = selected(args.tile)
    crs = int(rows[0]["epsg"])
    table = read_vectors(args, crs)
    with rasterio.open(args.source_mask) as source:
        if not matches_grid(source.crs, crs):
            raise ValueError("Parent grid and patch CRS differ.")
        extent = shapely.box(*source.bounds)
    (gap, _), _ = prepare_geometry(zip(table[args.field], table.geometry), extent.bounds)
    invalid = []
    for name in ("Mask_0p1m", "Mask_1m", "Mask_10m"):
        boxes, holes = [], []
        for row in rows:
            with rasterio.open(args.patches / name / (row["patch_id"] + ".tif")) as src:
                boxes.append(shapely.box(*src.bounds))
                bad = src.read(1) == 255
                if bad.any():
                    holes.extend(
                        shape(g)
                        for g, _ in shapes(bad.astype("uint8"), mask=bad, transform=src.transform)
                    )
        # A missing patch has no valid support on this grid.
        holes.append(extent.difference(shapely.union_all(boxes)))
        invalid.append(shapely.union_all(holes))
    results = retain(gap, extent, invalid)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as out:
        w = csv.writer(out)
        w.writerow(["tile_id", "country", "area_m2"])
        for g in sorted(results, key=lambda g: g.area):
            w.writerow([args.tile, rows[0]["country"], g.area])
    print(len(results), "complete objects")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tile", required=True)
    for k in ("source-mask", "vectors", "patches", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--field", default="class_id")
    p.add_argument("--layer")
    run(p.parse_args())
