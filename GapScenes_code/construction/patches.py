"""Rasterisation and patch generation from a reviewed 1 km parent tile."""

import argparse, csv
from pathlib import Path
import numpy as np
from affine import Affine
import rasterio
from rasterio.features import rasterize, shapes
from rasterio.windows import Window
import shapely
from shapely.geometry import shape

RGB_SIDE = 2500


def block_sum(arr, ratio):
    return arr.reshape(
        *arr.shape[:-2], arr.shape[-2] // ratio, ratio, arr.shape[-1] // ratio, ratio
    ).sum(axis=(-3, -1), dtype=np.uint32)


def read_chm(path, target):
    with rasterio.open(path) as src:
        data = src.read(1, masked=True).astype(np.float32)
        ratio = src.width // 1000
        assert src.shape == (1000 * ratio, 1000 * ratio) and ratio in (1, 2)
        assert np.allclose(
            tuple(src.transform * Affine.scale(ratio)), tuple(target), rtol=0, atol=0.001
        )
    valid = ~np.ma.getmaskarray(data) & np.isfinite(data.data)
    count = block_sum(valid, ratio)
    height = np.where(valid, data.data, 0).reshape(1000, ratio, 1000, ratio).sum((1, 3))
    out_valid = 100 * count >= 95 * ratio**2
    result = np.divide(height, count, out=np.full(height.shape, -9999, np.float32), where=out_valid)
    return result, out_valid


def polygon_parts(geom):
    if geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    if hasattr(geom, "geoms"):
        return [p for part in geom.geoms for p in polygon_parts(part)]
    return []


def valid_cell(cell, row, col, ratio, native, native_transform):
    bad = ~native[row * ratio : (row + 1) * ratio, col * ratio : (col + 1) * ratio]
    t = native_transform * Affine.translation(col * ratio, row * ratio)
    holes = [shape(g) for g, value in shapes(bad.astype(np.uint8), mask=bad, transform=t)]
    return cell.difference(shapely.union_all(holes))


def areas(tree, cells):
    indices, parts = tree.query(cells, predicate="intersects")
    if not len(indices):
        return np.zeros(len(cells), np.float64)
    overlap = shapely.intersection(cells[indices], tree.geometries[parts])
    return np.bincount(indices, weights=shapely.area(overlap), minlength=len(cells))


def reference(geometries, trees, native, native_transform, side, extra_valid=None):
    ratio = native.shape[0] // side
    t = native_transform * Affine.scale(ratio)
    n = block_sum(native, ratio)
    valid = 100 * n >= 95 * ratio**2
    if extra_valid is not None:
        valid &= extra_valid
    entries = [(g, k) for k, g in enumerate(geometries, 1) if not g.is_empty]
    if not entries:
        return np.where(valid, 0, 255).astype(np.uint8), t
    result = rasterize(entries, out_shape=(side, side), transform=t, fill=0, dtype="uint8")
    edges = rasterize(
        [(g.boundary, 1) for g, _ in entries],
        out_shape=result.shape,
        transform=t,
        fill=0,
        dtype="uint8",
        all_touched=True,
    )
    rows, cols = np.where((edges > 0) & valid)
    for start in range(0, len(rows), 4096):
        rr, cc = rows[start : start + 4096], cols[start : start + 4096]
        left, top = t.c + cc * t.a, t.f + rr * t.e
        cells = shapely.box(left, top + t.e, left + t.a, top)
        for i in np.flatnonzero(n[rr, cc] < ratio**2):
            cells[i] = valid_cell(cells[i], rr[i], cc[i], ratio, native, native_transform)
        g, o = (areas(tree, cells) for tree in trees)
        f = np.maximum(shapely.area(cells) - g - o, 0)
        cover = np.stack([f, g, o])
        ranked = np.sort(cover, axis=0)
        tie = (ranked[-1] - ranked[-2]) <= abs(t.a * t.e) * 1e-8
        result[rr, cc] = np.where(tie, 255, cover.argmax(0))
    result[~valid] = 255
    return result, t


def fine_coordinates(start, length, source_size, factor):
    source_index = (np.arange(start, start + length, dtype=np.float64) + 0.5) / factor - 0.5
    lower = np.floor(source_index).astype(np.int32)
    fraction = (source_index - lower).astype(np.float32)
    return (lower.clip(0, source_size - 1), (lower + 1).clip(0, source_size - 1), fraction)


def upsample_rgb(rgb, valid, row_start, col_start):
    """Masked bilinear interpolation at the fine pixel centres, using the whole parent grid."""
    factor = 5
    x0, x1, fx = fine_coordinates(col_start, RGB_SIDE, rgb.shape[2], factor)
    y0, y1, fy = fine_coordinates(row_start, RGB_SIDE, rgb.shape[1], factor)
    first_y, last_y = y0.min(), y1.max() + 1
    coarse_valid = valid[first_y:last_y]
    coarse_rgb = rgb[:, first_y:last_y]
    left = coarse_valid[:, x0] * (1 - fx)
    right = coarse_valid[:, x1] * fx
    weights = left + right
    horizontal = coarse_rgb[:, :, x0] * left + coarse_rgb[:, :, x1] * right
    output = np.empty((3, RGB_SIDE, RGB_SIDE), dtype=np.uint8)
    for start in range(0, RGB_SIDE, 250):
        indices = slice(start, start + 250)
        low, high = y0[indices] - first_y, y1[indices] - first_y
        weight = fy[indices, None]
        denom = weights[low] * (1 - weight) + weights[high] * weight
        total = horizontal[:, low] * (1 - weight) + horizontal[:, high] * weight
        mean = np.divide(total, denom, out=np.zeros_like(total), where=denom > 0)
        output[:, indices] = np.rint(mean).clip(0, 255).astype(np.uint8)
    iy = np.arange(row_start, row_start + RGB_SIDE) // factor
    ix = np.arange(col_start, col_start + RGB_SIDE) // factor
    output_valid = valid[np.ix_(iy, ix)]
    return output, output_valid


def area_mask(trees, valid, transform, bounds):
    """Use polygon area at crossed cells and centre rasterization in interiors."""
    if not valid.any():
        return np.full(valid.shape, 255, dtype=np.uint8)
    patch = shapely.box(*bounds)
    entries = [
        (tree.geometries[i], label)
        for label, tree in enumerate(trees, 1)
        for i in tree.query(patch, predicate="intersects")
    ]
    if not entries:
        return np.where(valid, 0, 255).astype(np.uint8)
    labels = rasterize(entries, out_shape=valid.shape, transform=transform, fill=0, dtype="uint8")
    boundary = rasterize(
        [(geometry.boundary, 1) for geometry, _ in entries],
        out_shape=valid.shape,
        transform=transform,
        all_touched=True,
        fill=0,
        dtype="uint8",
    )
    rows, cols = np.where((boundary != 0) & valid)
    cell_area = abs(transform.a * transform.e)
    for offset in range(0, len(rows), 4096):
        rr, cc = rows[offset : offset + 4096], cols[offset : offset + 4096]
        left = transform.c + cc * transform.a
        top = transform.f + rr * transform.e
        cells = shapely.box(left, top + transform.e, left + transform.a, top)
        gap, other = (areas(tree, cells) for tree in trees)
        forest = np.maximum(shapely.area(cells) - gap - other, 0)
        cover = np.stack([forest, gap, other])
        ranked = np.sort(cover, axis=0)
        ties = (ranked[-1] - ranked[-2]) <= cell_area * 1e-8
        labels[rr, cc] = np.where(ties, 255, cover.argmax(0))
    labels[~valid] = 255
    return labels


def selected(tile):
    index = Path(__file__).resolve().parents[1] / "benchmark" / "patches.csv"
    with index.open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["tile_id"] == tile]
    if not rows:
        raise ValueError("Unknown tile_id")
    return rows


def write(path, arr, crs, grid, nodata, valid=None, names=None):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        raise FileExistsError(path)
    if arr.ndim == 2:
        arr = arr[None]
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=arr.shape[1],
            width=arr.shape[2],
            count=arr.shape[0],
            dtype=arr.dtype,
            crs=crs,
            transform=grid,
            nodata=nodata,
            compress="deflate",
        ) as dst:
            dst.write(arr)
            if valid is not None:
                dst.write_mask(valid.astype("uint8") * 255)
            if names is not None:
                dst.descriptions = tuple(names)


def prepare_geometry(pairs, bounds):
    extent = shapely.box(*bounds)
    groups = {1: [], 2: []}
    for tag, geom in pairs:
        if tag not in groups:
            raise ValueError("Expected Gap (1) or Other (2)")
        if geom is not None:
            groups[tag].extend(polygon_parts(shapely.make_valid(geom).intersection(extent)))
    gap, other = [shapely.union_all(groups[i]) for i in (1, 2)]
    geoms = (gap.difference(other), other)
    return geoms, tuple(shapely.STRtree(polygon_parts(g)) for g in geoms)


def matches_grid(crs, epsg):
    from pyproj import CRS

    actual = CRS.from_user_input(crs)
    expected = CRS.from_epsg(epsg)
    if actual.to_epsg() == epsg:
        return True
    # Some legacy Lambert-93 WKT files reverse the standard parallels.
    if epsg != 2154 or actual.name.replace("_", ":") != "EPSG:2154":
        return False

    def parameters(crs):
        op = crs.coordinate_operation
        values = {p.name: p.value for p in op.params}
        values["standard parallels"] = sorted(
            values.pop(f"Latitude of {k} standard parallel") for k in ("1st", "2nd")
        )
        return op.method_name, values

    return parameters(actual) == parameters(expected)


def read_vectors(args, epsg):
    import geopandas as gpd

    frame = gpd.read_file(args.vectors, layer=args.layer)
    if matches_grid(frame.crs, epsg):
        return frame.set_crs(epsg=epsg, allow_override=True)
    return frame.to_crs(epsg)


def build(args):
    rows = selected(args.tile)
    epsg = int(rows[0]["epsg"])
    with (
        rasterio.open(args.rgb) as rgb,
        rasterio.open(args.source_mask) as fine,
        rasterio.open(args.chm) as height,
    ):
        if (rgb.crs, rgb.transform, rgb.shape) != (fine.crs, fine.transform, fine.shape):
            raise ValueError("Align the source validity grid with the orthophoto first.")
        if (
            rgb.width != rgb.height
            or rgb.width not in (2000, 10000)
            or rgb.dtypes != ("uint8",) * 3
        ):
            raise ValueError("Use an aligned 1 km RGB tile at 0.1 m or 0.5 m.")
        if (
            rgb.crs != height.crs
            or not matches_grid(rgb.crs, epsg)
            or rgb.transform.b
            or rgb.transform.d
        ):
            raise ValueError("Use a north-up tile in the indexed projected CRS.")
        if rgb.transform.a <= 0 or rgb.transform.e >= 0:
            raise ValueError("Unexpected axis direction")
        grid = rgb.transform
        valid = np.isin(fine.read(1), [0, 1, 2])
        t1 = grid * Affine.scale(rgb.width // 1000)
        chm, hgood = read_chm(args.chm, t1)
        table = read_vectors(args, epsg)
        geoms, trees = prepare_geometry(zip(table[args.field], table.geometry), rgb.bounds)
        one, _ = reference(geoms, trees, valid, grid, 1000, hgood)
        ten, _ = reference(geoms, trees, valid, grid, 100)
        fine_grid = grid * Affine.scale(rgb.width / 10000)
        coarse = rgb.read() if rgb.width == 2000 else None
        for row in rows:
            ry, rx = int(row["row"]) - 1, int(row["col"]) - 1
            i, j = ry * 2500, rx * 2500
            window = Window(j, i, 2500, 2500)
            t = fine_grid * Affine.translation(j, i)
            bounds = rasterio.windows.bounds(window, fine_grid)
            expected = [float(row[k]) for k in ("xmin", "ymin", "xmax", "ymax")]
            if not np.allclose(bounds, expected, rtol=0, atol=0.001):
                raise ValueError("Unexpected patch footprint")
            if coarse is None:
                image = rgb.read(window=window)
                ok = valid[i : i + 2500, j : j + 2500]
            else:
                image, ok = upsample_rgb(coarse, valid, i, j)
            labels = area_mask(trees, ok, t, bounds)
            crop = np.s_[ry * 250 : ry * 250 + 250, rx * 250 : rx * 250 + 250]
            low = np.s_[ry * 25 : ry * 25 + 25, rx * 25 : rx * 25 + 25]
            paired = (one[crop] != 255) & hgood[crop] & (block_sum(ok & (labels != 255), 10) >= 95)
            for name, arr, factor, nodata in [
                ("RGB_0p1m", image, 1, None),
                ("Mask_0p1m", labels, 1, 255),
                ("CHM_1m", chm[crop], 10, -9999),
                ("Mask_1m", one[crop], 10, 255),
                ("Mask_10m", ten[low], 100, 255),
                ("paired_valid_mask_1m", paired.astype("uint8"), 10, None),
            ]:
                write(
                    args.output / name / (row["patch_id"] + ".tif"),
                    arr,
                    rasterio.crs.CRS.from_epsg(epsg),
                    t * Affine.scale(factor),
                    nodata,
                    ok if name == "RGB_0p1m" else None,
                )
            print(row["patch_id"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("rgb", "source-mask", "chm", "vectors", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--tile", required=True)
    p.add_argument("--field", default="class_id")
    p.add_argument("--layer")
    build(p.parse_args())
