"""Offline tests of area assignment and seasonal composites."""

import shapely
from affine import Affine
import numpy as np
from patches import prepare_geometry, reference, area_mask
from seasonal import composite


def test():
    from objects import retain

    box = shapely.box
    small = box(1, 1, 1.9, 1.9)
    second = box(1.9, 1.9, 3, 3)
    data = shapely.union_all([small, second, box(0, 3, 1, 5), box(4, 4, 4.3, 4.4)])
    parent = box(0, 0, 5, 5)
    assert len(retain(data, parent, [])) == 1
    assert not retain(data, parent, [box(1, 1, 1.2, 1.2)])
    grid = Affine(1, 0, 0, 0, -1, 1)
    bounds = (0, 0, 1, 1)
    valid = np.ones((10, 10), bool)
    for gap, other, expect in [(0.4, 0.3, 1), (0.5, 0, 255), (0.8, 0.6, 2), (0.2, 0.2, 0)]:
        pairs = [(1, shapely.box(0, 0, gap, 1))]
        if other:
            pairs.append((2, shapely.box(1 - other, 0, 1, 1)))
        gs, trees = prepare_geometry(pairs, bounds)
        assert reference(gs, trees, valid, grid * Affine.scale(0.1), 1)[0].item() == expect
        assert area_mask(trees, np.ones((1, 1), bool), grid, bounds).item() == expect
    gs, trees = prepare_geometry([], bounds)
    for count, expect in [(94, 255), (95, 0)]:
        ok = (np.arange(100) < count).reshape(10, 10)
        assert reference(gs, trees, ok, grid * Affine.scale(0.1), 1)[0].item() == expect
    assert (
        reference(gs, trees, valid, grid * Affine.scale(0.1), 1, np.zeros((1, 1), bool))[0].item()
        == 255
    )
    arr = np.array([[-10, -20, 10, 2], [-20, -30, 10, 4], [-9999] * 4]).T.reshape(4, 1, 3)
    vals = composite([arr], "Sentinel1")
    assert np.isclose(vals[2, 0, 0], 10) and vals[-1, 0, 2] == 0 and vals[0, 0, 2] == -9999
    s2 = [np.full((11, 1, 1), j) for j in (1, 3, 0)]
    assert np.array_equal(composite(s2, "Sentinel2").ravel(), [2] * 10 + [4, 2])
    print("Offline construction tests passed.")


if __name__ == "__main__":
    test()
