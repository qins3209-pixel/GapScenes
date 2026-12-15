import torch
from torch import nn
from torch.nn import functional as F
from common import FineUNet, FINE_WINDOW

SIDE = 10 * FINE_WINDOW


class NativeRGBUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = FineUNet("RGB")
        self.detail = nn.Sequential(
            nn.Conv2d(11, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 12, 3, padding=1),
            nn.PixelShuffle(2),
        )
        nn.init.zeros_(self.detail[2].weight)
        nn.init.zeros_(self.detail[2].bias)

    def forward(self, rgb):
        downsample_two, activate, downsample_five = self.backbone.rgb
        local = activate(downsample_two(rgb))
        coarse = self.backbone.body(downsample_five(local))
        context = F.interpolate(coarse, size=local.shape[-2:], mode="bilinear", align_corners=False)
        base = F.interpolate(coarse, size=rgb.shape[-2:], mode="bilinear", align_corners=False)
        return base + self.detail(torch.cat((local, context), dim=1))


def check_source(image, label):
    assert image.shape == label.shape == (2500, 2500)
    assert image.transform == label.transform and image.crs == label.crs
    assert image.count == 3 and label.count == 1 and label.nodata == 255


def rgb_stats(metadata, device):
    return [
        torch.as_tensor(metadata["stats"]["rgb"][k], device=device, dtype=torch.float32)[
            None, :, None, None
        ]
        for k in ("mean", "std")
    ]


def normalize(rgb, valid, stats, device, augmentation=None):
    x = torch.as_tensor(rgb, device=device, dtype=torch.float32) / 255
    if augmentation is not None:
        gain, bias = (torch.as_tensor(a, device=device)[:, None, None, None] for a in augmentation)
        x = (x * gain + bias).clamp(0, 1)
    x = ((x - stats[0]) / stats[1]).masked_fill(~torch.as_tensor(valid, device=device)[:, None], 0)
    return x.contiguous(memory_format=torch.channels_last)


def pooled(probs, valid):
    if valid.ndim == 2:
        valid = valid[None, None]
    fraction = F.avg_pool2d(valid.float(), 10)
    mean = F.avg_pool2d(probs * valid, 10) / fraction.clamp_min(0.01)
    return mean, fraction >= 0.94999
