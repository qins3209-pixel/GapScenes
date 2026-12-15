"""Resolve release files by relative path or by archive member in the manifest."""

from contextlib import contextmanager
from functools import lru_cache
import os, io, csv
from pathlib import Path
from zipfile import ZipFile
import rasterio
from rasterio.io import MemoryFile

BASE = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("GAPSCENES_DATASET", BASE / "dataset")).resolve()
OUT = Path(os.environ.get("GAPSCENES_RUN", BASE / "run")).resolve()
DOC = DATA / "Documentation"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def records():
    current = read_csv(DOC / "patch_index.csv")
    saved = read_csv(BASE / "benchmark" / "patches.csv")
    lookup = {r["patch_id"]: r for r in current}
    if len(lookup) != len(current) or set(lookup) != {r["patch_id"] for r in saved}:
        raise ValueError("Expected the 990-patch release. Check GAPSCENES_DATASET.")
    ordered = [lookup[r["patch_id"]] for r in saved]
    for r, s in zip(ordered, saved):
        for k in ("tile_id", "country", "site", "split", "row", "col"):
            if r[k] != s[k]:
                raise ValueError((r["patch_id"], k))
    return ordered


@lru_cache(maxsize=1)
def archives():
    if (DOC / "file_manifest.csv").exists():
        data = read_csv(DOC / "file_manifest.csv")
    else:
        with ZipFile(DOC / "GapScenes_metadata.zip") as z:
            text = z.read("file_manifest.csv").decode("utf-8-sig")
        data = list(csv.DictReader(io.StringIO(text)))
    return {r["relative_path"]: (r["archive_path"], r["archive_member"]) for r in data}


@contextmanager
def open_raster(path):
    path = Path(path).resolve()
    rel = path.relative_to(DATA).as_posix()
    if path.is_file():
        with rasterio.open(path) as src:
            yield src
    else:
        arc, member = archives()[rel]
        srcfile = (DATA / arc).resolve()
        srcfile.relative_to(DATA)
        with ZipFile(srcfile) as z:
            buf = z.read(member)
        with MemoryFile(buf) as mf, mf.open() as src:
            yield src
