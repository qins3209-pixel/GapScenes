"""Read paired images and reference labels on the airborne grids."""

from affine import Affine
import numpy as np
from release_io import open_raster, DATA


def read_chm_label(row):
    with open_raster(DATA / row["Mask_1m"]) as ds, open_raster(DATA / row["CHM_1m"]) as chm:
        assert ds.shape == chm.shape == (250, 250)
        assert (ds.crs, ds.transform) == (chm.crs, chm.transform)
        height = chm.read(1)
        valid = np.isfinite(height) & (height != chm.nodata)
        y = ds.read(1)
        y[~valid] = 255
        height[~valid] = np.nan
        return height, y, (ds.crs, ds.transform)


def check_rgb(src, target):
    assert src.shape == (2500, 2500) and src.count == 3 and src.crs == target[0]
    assert (src.transform * Affine.scale(10)).almost_equals(target[1], precision=1e-6)


def joint_labels(label, native_valid):
    h, w = label.shape
    count = native_valid.reshape(h, 10, w, 10).sum((1, 3))
    return np.where(count >= 95, label, 255).astype(np.uint8)


def complete_patch(row):
    height, y, target = read_chm_label(row)
    with open_raster(DATA / row["RGB_0p1m"]) as ds:
        check_rgb(ds, target)
        image = ds.read()
        valid = ds.dataset_mask() > 0
    return image, valid, height, joint_labels(y, valid)


def accumulated_stats(total, squares, count):
    assert count > 0
    mean = total / count
    std = np.sqrt(np.maximum(squares / count - mean**2, 1e-6))
    return dict(mean=np.atleast_1d(mean).tolist(), std=np.atleast_1d(std).tolist())
