import numpy as np


def pooled_10m(prob, target_1m, target_10m):
    valid = target_1m != 255
    counts = valid.reshape(25, 10, 25, 10).sum((1, 3))
    sums = (prob * valid[None]).reshape(3, 25, 10, 25, 10).sum((2, 4))
    coarse = np.divide(sums, counts[None], out=np.zeros_like(sums), where=counts[None] > 0)
    return coarse, np.where(counts >= 95, target_10m, 255).astype(np.uint8)
