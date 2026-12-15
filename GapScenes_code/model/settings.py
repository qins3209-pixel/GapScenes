import common
from release_io import records

INPUTS = ("S1", "S2", "S1+S2", "AEF", "RGB", "CHM", "RGB+CHM")


def split():
    rows = records()
    return [r for r in rows if r["split"] == "train"], [r for r in rows if r["split"] == "test"]


def ck(c, n):
    return common.checkpoint_path(c, "RGB_0p1m" if n == "RGB" else n)


def weight(c, n):
    return ck(c, n)
