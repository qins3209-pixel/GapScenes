"""Normalisation and window sampling for airborne training."""

import numpy as np
import torch


def normalize(rgb, valid, height, meta, device, photometric=None):
    colors = torch.as_tensor(rgb, device=device, dtype=torch.float32) / 255
    if photometric is not None:
        gain, bias = (torch.as_tensor(p, device=device)[:, None, None, None] for p in photometric)
        colors = (colors * gain + bias).clamp(0, 1)
    mu, sd = (
        torch.tensor(meta["rgb"][k], dtype=torch.float32, device=device)[None, :, None, None]
        for k in ("mean", "std")
    )
    colors = ((colors - mu) / sd).masked_fill(~torch.as_tensor(valid, device=device)[:, None], 0)
    chm = torch.as_tensor(height, device=device, dtype=torch.float32)[:, None]
    mean, std = (meta["chm"][k][0] for k in ("mean", "std"))
    chm = ((torch.asinh(chm / 10) - mean) / std).nan_to_num(nan=0)
    return colors.contiguous(memory_format=torch.channels_last), chm


def window_batches(count, per_epoch, rng):
    order = rng.permutation(count)
    position = 0
    while True:
        left = count - position
        if left >= per_epoch:
            ids = order[position : position + per_epoch]
            position += per_epoch
        else:
            prev = order[position:]
            order = rng.permutation(count)
            position = per_epoch - left
            ids = np.r_[prev, order[:position]]
        yield ids
