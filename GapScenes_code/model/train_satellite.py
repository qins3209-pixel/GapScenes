from settings import split, weight
import common, satellite
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import numpy as np


def get_features(rows):
    out = defaultdict(list)
    labs = []
    with ThreadPoolExecutor(4) as pool:
        for x, y in pool.map(satellite.read_patch, rows):
            for k, v in x.items():
                out[k].append(v)
            labs.append(y)
    out = {k: np.stack(v) for k, v in out.items()}
    y = np.stack(labs)
    return out, y


def main():
    train, test = split()
    rows = train
    feat, y = get_features(rows)
    assert len(train) == 792 and len(test) == 198 and (y[:792] != 255).any((1, 2)).all()
    device = common.runtime()
    for c in ("france", "america", "pooled"):
        idx = [i for i, r in enumerate(train) if c == "pooled" or r["country"] == c]
        subset = {k: v[idx] for k, v in feat.items()}
        labels = y[idx]
        stats = satellite.standardizers(subset, labels)
        x = satellite.prepare(subset, stats)
        active = (labels != 255).any((1, 2))
        for n in common.SAT_MODELS:
            if not weight(c, n).exists():
                print("Training", c, n, flush=True)
                satellite.train_one(c, n, x[n][active], labels[active], stats, device)
        del x, subset


if __name__ == "__main__":
    main()
