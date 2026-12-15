"""Compute the reported tables from patch IDs and 10 m maps. Only NumPy is needed."""

from pathlib import Path
import argparse, csv
import numpy as np

BENCH = Path(__file__).resolve().parent / "benchmark"
REGIONS = ("america", "france")
NAMES = ("S1", "S2", "S1+S2", "AEF", "RGB", "CHM", "RGB+CHM")
LABELS = ("Forest", "Gap", "Other")
METRICS = ("Accuracy", "Gap_precision", "Gap_recall", "Gap_F1", "Gap_IoU", "mIoU")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summary(rows, output):
    tiles = {}
    for r in rows:
        if tiles.setdefault(r["tile_id"], r["split"]) != r["split"]:
            raise ValueError("A parent tile occurs in both splits.")
    groups = []
    for c in (*REGIONS, "all"):
        group = [r for r in rows if c == "all" or r["country"] == c]
        for s in sorted({r["site"] for r in group} if c != "all" else []) + ["all"]:
            part = [r for r in group if s == "all" or r["site"] == s]
            counts = dict(country=c, site=s)
            for split in ("train", "test"):
                sub = [r for r in part if r["split"] == split]
                counts[split + "_tiles"] = len({r["tile_id"] for r in sub})
                counts[split + "_patches"] = len(sub)
            groups.append(counts)
    save(output / "table1.csv", groups)
    objects = read(BENCH / "gap_object_areas.csv")
    stats = []
    covers = []
    for c in (*REGIONS, "all"):
        g = [r for r in rows if c == "all" or r["country"] == c]
        areas = np.array([float(r["area_m2"]) for r in objects if c == "all" or c == r["country"]])
        v = np.array([int(r["valid_label_0p1m"]) for r in g])
        a = np.array([int(r["gap_label_0p1m"]) for r in g])
        if np.any(v <= 0):
            raise ValueError("Patch without valid labels")
        if c != "all":
            covers.extend(
                dict(patch_id=r["patch_id"], country=c, split=r["split"], gap_pct=pct)
                for r, pct in zip(g, 100 * a / v)
            )
        stats.append(
            dict(
                country=c,
                gap_km2=a.sum() * 1e-8,
                gap_pct=100 * a.sum() / v.sum(),
                n_complete=len(areas),
                median_m2=np.median(areas),
                below100_pct=100 * np.mean(areas < 100),
                below500_pct=100 * np.mean(areas < 500),
                below500_area_pct=100 * areas[areas < 500].sum() / areas.sum(),
                patches_le5=int((100 * a <= 5 * v).sum()),
                no_gap=int((a == 0).sum()),
                top100_area_pct=100 * a[np.argsort(a / v)[-100:]].sum() / a.sum(),
            )
        )
    save(output / "gap_statistics.csv", stats)
    save(output / "patch_cover.csv", covers)


def divide(a, b):
    return float(a) / float(b) if b else float("nan")


def score(y, pred, mask):
    m = np.bincount(3 * y[mask].astype(int) + pred[mask], minlength=9).reshape(3, 3)
    d = m.diagonal()
    col, row = m.sum(axis=0), m.sum(axis=1)
    iou = [divide(d[i], col[i] + row[i] - d[i]) for i in range(3)]
    result = dict(
        total=m.sum(),
        gap_pixels=row[1],
        TP=d[1],
        FP_forest=m[0, 1],
        FP_other=m[2, 1],
        FN=row[1] - d[1],
        Accuracy=divide(m.trace(), m.sum()),
        Gap_precision=divide(d[1], col[1]),
        Gap_recall=divide(d[1], row[1]),
        Gap_F1=divide(2 * d[1], row[1] + col[1]),
        Gap_IoU=iou[1],
        mIoU=np.mean(iou),
        reference_cover=divide(row[1], m.sum()),
        predicted_cover=divide(col[1], m.sum()),
    )
    return m, result


def display(x):
    return "<0.001" if 0 < x < 0.0005 else f"{x:.3f}"


def run(folder, output):
    rows = read(BENCH / "patches.csv")
    lookup = {r["patch_id"]: r for r in rows if r["split"] == "test"}
    with np.load(folder / "reference.npz", allow_pickle=False) as z:
        ids = z["ids"].tolist()
        y = z["target"]
    if len(ids) != len(lookup) or set(ids) != set(lookup) or y.shape != (len(ids), 25, 25):
        raise ValueError("Check patch IDs and array shapes.")
    if not np.isin(y, [0, 1, 2, 255]).all():
        raise ValueError("Unknown reference class")
    good = y != 255
    counts = [int(lookup[i]["all_inputs_valid_pixels_10m"]) for i in ids]
    if not np.array_equal(good.sum((1, 2)), counts):
        raise ValueError("Unexpected valid pixel counts")
    countries = np.array([lookup[i]["country"] for i in ids])
    sites = np.array([lookup[i]["site"] for i in ids])
    scores = []
    matrices = []
    agreement = []
    for c in (*REGIONS, "pooled"):
        with np.load(folder / (c + ".npz"), allow_pickle=False) as z:
            if ids != z["ids"].tolist():
                raise ValueError(c + " patch order differs")
            preds = {n: z[n.replace("+", "_plus_")] for n in NAMES}
        for n, a in preds.items():
            if not np.array_equal(a != 255, good) or not np.isin(a, [0, 1, 2, 255]).all():
                raise ValueError((c, n, "Inconsistent mask or class codes"))
            for region in REGIONS:
                mask = good & (countries == region)[:, None, None]
                m, result = score(y, a, mask)
                key = dict(train=c, test=region, input=n)
                scores.append(dict(**key, **result))
                for i, label in enumerate(LABELS):
                    matrices.append(
                        dict(
                            **key, reference=label, **dict(zip(["pred_" + j for j in LABELS], m[i]))
                        )
                    )
        if c != "pooled":
            for site in sorted(set(sites[countries == c])) + ["all"]:
                group = countries == c
                if site != "all":
                    group &= sites == site
                mask = (y == 1) & group[:, None, None]
                a, b = preds["AEF"][mask] == 1, preds["S1+S2"][mask] == 1
                agreement.append(
                    dict(
                        country=c,
                        site=site,
                        gap_pixels=len(a),
                        both=(a & b).sum(),
                        AEF_only=(a & ~b).sum(),
                        S1_S2_only=(~a & b).sum(),
                        neither=(~a & ~b).sum(),
                    )
                )
    summary(rows, output)
    save(output / "metrics_42.csv", scores)
    save(output / "confusion.csv", matrices)
    save(output / "detection_overlap.csv", agreement)
    for name, keep, fields in [
        ("table2", lambda r: r["train"] == r["test"], METRICS),
        ("table3", lambda r: r["train"] != "pooled" and r["train"] != r["test"], METRICS[1:4]),
        ("pooled", lambda r: r["train"] == "pooled", METRICS),
    ]:
        save(
            output / (name + ".csv"),
            [
                dict(
                    train=r["train"],
                    test=r["test"],
                    input=r["input"],
                    **{k: display(r[k]) for k in fields},
                )
                for r in scores
                if keep(r)
            ],
        )
    print(
        f"{len(scores)} model/test combinations, {sum(n>0 for n in counts)} test patches, {good.sum():,} eligible pixels"
    )
    print("Results written to", output.resolve())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, default=BENCH / "predictions")
    p.add_argument("--output", type=Path, default=Path("results"))
    args = p.parse_args()
    run(args.predictions, args.output)
