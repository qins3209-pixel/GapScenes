from pathlib import Path
import common, native_rgb
from settings import ck, INPUTS
from release_io import OUT as ROOT
import torch


def load(folder, region, name):
    p = Path(folder) / "checkpoints" / region / ck(region, name).name
    state = torch.load(p, map_location="cpu", weights_only=True)
    meta = state["meta"]
    model = (
        common.SatelliteUNet(meta["channels"])
        if name in common.SAT_MODELS
        else native_rgb.NativeRGBUNet() if name == "RGB" else common.FineUNet(name)
    )
    model.load_state_dict(state["model"], strict=True)
    return model.eval(), meta


if __name__ == "__main__":
    for region in ["america", "france", "pooled"]:
        for name in INPUTS:
            model, meta = load(ROOT, region, name)
            print(region, name, len(meta["history"]))
