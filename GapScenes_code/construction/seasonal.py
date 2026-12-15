"""Build seasonal Sentinel inputs and annual embeddings on a parent tile grid."""

import argparse, datetime as dt, warnings
from pathlib import Path
import numpy as np
import rasterio
from rasterio.warp import transform_geom
from shapely.geometry import box, mapping
from patches import selected, write

NODATA = -9999.0
S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
SEASONS = {"spring": (3, 4, 5), "summer": (6, 7, 8), "autumn": (9, 10, 11), "winter": (1, 2, 12)}


def month_window(year_month: str) -> tuple[str, str]:
    start = dt.date.fromisoformat(year_month + "-01")
    end = dt.date(start.year + (start.month == 12), 1 if start.month == 12 else start.month + 1, 1)
    return start.isoformat(), end.isoformat()


def grid_params(feature: dict) -> dict:
    p = feature["properties"]
    return {
        "crs": p["native_crs"],
        "crs_transform": [10, 0, p["xmin"], 0, -10, p["ymax"]],
        "dimensions": [p["cols10"], p["rows10"]],
        "format": "GEO_TIFF",
    }


def make_collection(ee, feature: dict, year_month: str, sensor: str):
    start, end = month_window(year_month)
    geom = ee.Geometry(feature["geometry"])
    if sensor == "Sentinel1":
        collection = (
            ee.ImageCollection("COPERNICUS/S1_GRD")
            .filterBounds(geom)
            .filterDate(start, end)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.eq("resolution_meters", 10))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
            .select(["VV", "VH"])
        )
    else:

        def mask_scl(image):
            scl = image.select("SCL")
            clear = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6))
            clear = clear.And(image.select("probability").lt(50))
            return image.select(S2_BANDS).updateMask(clear)

        s2_sr = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(geom)
            .filterDate(start, end)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 50))
        )
        s2_clouds = (
            ee.ImageCollection("COPERNICUS/S2_CLOUD_PROBABILITY")
            .filterBounds(geom)
            .filterDate(start, end)
        )
        collection = s2_sr.linkCollection(s2_clouds, ["probability"]).map(mask_scl)
    return collection, geom, start, end


def make_image(ee, collection, geom, sensor: str):
    if sensor == "Sentinel1":
        value = collection.median().rename(["VV_dB", "VH_dB"]).toFloat()
        # The collection is in dB. Convert the difference back to a linear
        # power ratio; dividing dB numbers would not be VV/VH.
        ratio = (
            ee.Image(10)
            .pow(value.select("VV_dB").subtract(value.select("VH_dB")).divide(10))
            .rename("VV_div_VH")
            .toFloat()
        )
        count = collection.select("VV").count().rename("obs_count").toFloat()
    else:
        value = collection.median().select(S2_BANDS).multiply(0.0001).toFloat()

        def all_ten_valid(image):
            return image.select(S2_BANDS).mask().reduce(ee.Reducer.min()).rename("valid")

        count = collection.map(all_ten_valid).sum().rename("obs_count").toFloat()
    # A fixed nodata value makes missing observations distinguishable from 0 reflectance.
    bands = [value, ratio, count] if sensor == "Sentinel1" else [value, count]
    return ee.Image.cat(*bands).unmask(NODATA, False).clip(geom)


def composite(months, sensor):
    """Input arrays contain values followed by an observation count."""
    n = 3 if sensor == "Sentinel1" else 10
    if not months:
        blank = np.full((n + 2, 100, 100), NODATA, dtype="float32")
        blank[-2:] = 0
        return blank
    x = np.stack(months).astype("float32")
    good = np.isfinite(x).all(1) & (x != NODATA).all(1) & (x[:, -1] > 0)
    counts = np.where(good, x[:, -1], 0)
    usable = good.any(0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
        med = np.nanmedian(np.where(good[:, None], x[:, :-1], np.nan), axis=0)
    if sensor == "Sentinel1":
        med[2] = 10 ** ((med[0] - med[1]) / 10)
    return np.concatenate(
        [np.where(usable, med, NODATA), counts.sum(0)[None], good.sum(0)[None]]
    ).astype("float32")


def download(image, feature, count):
    import requests

    response = requests.get(image.getDownloadURL(grid_params(feature)), timeout=180)
    if not response.ok:
        raise RuntimeError(f"Earth Engine export failed with status {response.status_code}")
    with rasterio.io.MemoryFile(response.content) as mf, mf.open() as src:
        if src.shape != (100, 100) or src.count != count:
            raise ValueError("Unexpected Earth Engine array shape")
        return src.read().astype("float32")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tile", required=True)
    p.add_argument("--project", required=True)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    import ee

    ee.Initialize(project=args.project)
    rows = selected(args.tile)
    first = rows[0]
    crs = "EPSG:" + first["epsg"]
    dx = (float(first["xmax"]) - float(first["xmin"])) / 25
    dy = (float(first["ymax"]) - float(first["ymin"])) / 25
    x = float(first["xmin"]) - (int(first["col"]) - 1) * 25 * dx
    y = float(first["ymax"]) + (int(first["row"]) - 1) * 25 * dy
    feature = {
        "geometry": transform_geom(
            crs, "EPSG:4326", mapping(box(x, y - 100 * dy, x + 100 * dx, y))
        ),
        "properties": {"native_crs": crs, "xmin": x, "ymax": y, "cols10": 100, "rows10": 100},
    }
    for key, sensor, bands in [
        ("S1", "Sentinel1", ["VV_dB", "VH_dB", "VV_div_VH"]),
        ("S2", "Sentinel2", S2_BANDS),
        ("AEF", "AEF", None),
    ]:
        year = int(first[key.lower() + "_year"])
        if key == "AEF":
            names = [f"A{i:02d}" for i in range(64)]
            images = (
                ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL")
                .filterDate(f"{year}-01-01", f"{year+1}-01-01")
                .filterBounds(ee.Geometry(feature["geometry"]))
            )
            if not images.size().getInfo():
                raise ValueError("No annual embedding for the requested tile")
            data = download(
                images.select(names).mosaic().toFloat().unmask(NODATA, False), feature, 64
            )
        else:
            segments, names = [], []
            for season, months in SEASONS.items():
                arrays = []
                for m in months:
                    col, geom, _, _ = make_collection(ee, feature, f"{year}-{m:02d}", sensor)
                    if col.size().getInfo():
                        arrays.append(
                            download(make_image(ee, col, geom, sensor), feature, len(bands) + 1)
                        )
                segments.append(composite(arrays, sensor))
                names.extend(
                    f"{year}-{season}:{b}" for b in bands + ["obs_count", "valid_month_count"]
                )
            data = np.concatenate(segments)
        for r in rows:
            i, j = (int(r["row"]) - 1) * 25, (int(r["col"]) - 1) * 25
            grid = rasterio.transform.from_origin(float(r["xmin"]), float(r["ymax"]), dx, dy)
            dest = (
                args.output
                / ("AEF_10m" if key == "AEF" else key + "_seasonal_10m")
                / (r["patch_id"] + ".tif")
            )
            write(dest, data[:, i : i + 25, j : j + 25], crs, grid, NODATA, names=names)
        print(sensor, year, len(rows), "patches")


if __name__ == "__main__":
    main()
