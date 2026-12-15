from release_io import open_raster
import common, fine_data, native_rgb
from release_io import DATA, OUT
from collections import defaultdict
import numpy as np
from rasterio.windows import Window


def prepare(train, manifest, TRAIN):
    CACHE = OUT / "window_cache" / TRAIN
    META = OUT / "checkpoints" / TRAIN / "fine_training.json"
    n = len(manifest)
    CACHE.mkdir(parents=True, exist_ok=True)
    grouped = defaultdict(list)
    for m in manifest:
        grouped[m["patch_id"]].append(m)
    if (CACHE / "complete.txt").is_file() and META.is_file():
        assert (CACHE / "complete.txt").read_text().strip() == str(n)
        return
    shapes = {
        "rgb": ((n, 3, 960, 960), "uint8"),
        "valid": ((n, 960, 120), "uint8"),
        "chm": ((n, 96, 96), "float32"),
        "y": ((n, 96, 96), "uint8"),
        "y_native": ((n, 960, 960), "uint8"),
    }
    arrays = {
        key: np.lib.format.open_memmap(CACHE / (key + ".npy"), mode="w+", shape=s, dtype=d)
        for key, (s, d) in shapes.items()
    }
    class1 = np.zeros(3, np.int64)
    class01 = np.zeros(256, np.int64)
    rsum, rsq = np.zeros(3), np.zeros(3)
    hsum = hsq = 0.0
    nr = nh = 0
    print(
        "Caching", n, "original 96 m windows across", len(grouped), "training patches.", flush=True
    )
    for i, row in enumerate(train, 1):
        entries = grouped.get(row["patch_id"], [])
        if not entries:
            continue
        height, y, geo = fine_data.read_chm_label(row)
        with (
            open_raster(DATA / row["RGB_0p1m"]) as img,
            open_raster(DATA / row["Mask_0p1m"]) as label,
        ):
            fine_data.check_rgb(img, geo)
            native_rgb.check_source(img, label)
            for m in entries:
                key = m["window"]
                ry, rx = m["row_1m"], m["col_1m"]
                sub = (slice(ry, ry + 96), slice(rx, rx + 96))
                box = Window(10 * rx, 10 * ry, 960, 960)
                good = img.dataset_mask(window=box) > 0
                rgb = img.read(window=box)
                yn = label.read(1, window=box)
                yn[~good] = 255
                yc = fine_data.joint_labels(y[sub], good)
                ok = yc != 255
                count = np.bincount(yc[ok], minlength=3)
                assert count.tolist() == [m["forest"], m["gap"], m["other"]]
                class1 += count
                class01 += np.bincount(yn.ravel(), minlength=256)
                h = height[sub]
                arrays["rgb"][key] = rgb
                arrays["valid"][key] = np.packbits(good, axis=-1)
                arrays["chm"][key] = h
                arrays["y"][key] = yc
                arrays["y_native"][key] = yn
                pixels = rgb[:, ::13, ::13][:, good[::13, ::13]].astype(np.float64) / 255
                rsum += pixels.sum(axis=1)
                rsq += (pixels**2).sum(axis=1)
                nr += pixels.shape[1]
                heights = np.arcsinh(h[::4, ::4][ok[::4, ::4]].astype(np.float64) / 10)
                hsum += heights.sum()
                hsq += (heights**2).sum()
                nh += len(heights)
        if i % 100 == 0 or i == len(train):
            print("Cached training patch", i, "/", len(train), flush=True)
    assert class01[3:255].sum() == 0 and np.all(class01[:3] > 0) and np.all(class1 > 0)
    for a in arrays.values():
        a.flush()
    report = dict(
        country=TRAIN,
        windows=n,
        supported_patches=len(grouped),
        all_train_patches=len(train),
        class_pixels=class1.tolist(),
        native_class_pixels=class01[:3].tolist(),
        native_ignored=int(class01[255]),
        rgb=fine_data.accumulated_stats(rsum, rsq, nr),
        chm=fine_data.accumulated_stats(hsum, hsq, nh),
    )
    common.write_csv(META.parent / "highres_training_windows.csv", manifest)
    common.write_json(META, report)
    (CACHE / "complete.txt").write_text(str(n))
    print("Cached and verified actual training windows", n, flush=True)
