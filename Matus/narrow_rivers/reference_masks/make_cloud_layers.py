"""
VIIRS cloud layers + scene IDs per date (meeting decision 2026-11-28).

Clip each date's VIIRS image to where it is completely cloud-free BEFORE the
"perfect labels" step, so no time goes into perfecting Landsat cells that sit under
a VIIRS cloud. You draw polygons over cloudy VIIRS pixels in QGIS; a cell touched
in any part is dropped everywhere downstream (select_cells, apply_overrides,
train_unet). Rule in viirs_clouds.py.

--init    creates, once per date, the empty hand layer
            reference_masks/<date>/viirs_clouds/viirs_clouds_<date>.shp (+ qml)
          (existing layers are never touched), the VIIRS grid helper
            reference_masks/viirs_grid_box.geojson (+ qml) -- every 375 m cell, outline only,
          and the scene IDs (below). 2025-07-04 (held-out test date) gets ONLY its cloud
          layer + scene IDs: no base, no RF, no labels.
--ids     only (re)writes the scene IDs.
--apply   reads the cloud layers (read-only) and writes per date
            <date>/<date>_clear_375m.tif (+ qml)     1 clear, 0 cloud
            <date>/<date>_clear_outline.geojson (+ qml)  usable AND clear = perfect only here
          plus a table: cloudy cells, usable cells lost, done cells and override polygons
          under cloud. Recorded in reference_masks/cloud_runs/<stamp>/.

Scene IDs -> <date>/scene_ids.json and reference_masks/scene_ids.csv:
  Landsat   scene_id, product_id, acquired time   (patches/patch_tracking.csv)
  VIIRS     granule, full SVI01-05 file names in narrow_rivers/data/viirs/, start time,
            gap to Landsat, VZA
  Sentinel-2  every PRODUCT_ID over the box on the chosen day (GEE metadata only,
            nothing downloaded). Dates with S2 on disk: the day used in the patch README.
            Others: least-cloud day within +-2 days (add_sentinel._pick_scene). None -> "none".

Run from Matus/:
    .venv\\Scripts\\python.exe narrow_rivers\\reference_masks\\make_cloud_layers.py --init
    .venv\\Scripts\\python.exe narrow_rivers\\reference_masks\\make_cloud_layers.py --apply
"""

import os, re, sys, csv, glob, json, argparse, datetime
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box as sbox, mapping, shape
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
NR_ROOT = os.path.dirname(HERE)
PATCHES = os.path.join(NR_ROOT, "patches")
sys.path.insert(0, PATCHES)
sys.path.insert(0, HERE)
import patch_config as C
import build_patches as B          # _empty_shapefile
import make_fractions as MF        # _read_shp, _read_dbf
import viirs_clouds as VC

DATES = ["2023-04-19", "2023-05-05", "2023-07-24", "2023-10-04", "2024-04-21",
         "2024-06-22", "2024-09-02", "2025-07-04", "2026-03-26", "2026-08-01"]
HELD_OUT = "2025-07-04"
VIIRS_DIR = os.path.join(NR_ROOT, "data", "viirs")

CLOUD_QML = """<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.34" styleCategories="Symbology">
  <renderer-v2 type="singleSymbol" symbollevels="0">
    <symbols>
      <symbol type="fill" name="0" alpha="1"><layer class="SimpleFill" enabled="1">
        <prop k="style" v="b_diagonal"/><prop k="color" v="255,60,200,255"/>
        <prop k="outline_color" v="255,60,200,255"/><prop k="outline_width" v="0.6"/>
      </layer></symbol>
    </symbols>
  </renderer-v2>
</qgis>
"""

GRID_QML = """<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.34" styleCategories="Symbology">
  <renderer-v2 type="singleSymbol" symbollevels="0">
    <symbols>
      <symbol type="fill" name="0" alpha="1"><layer class="SimpleFill" enabled="1">
        <prop k="style" v="no"/><prop k="outline_color" v="255,255,255,160"/>
        <prop k="outline_width" v="0.15"/></layer></symbol>
    </symbols>
  </renderer-v2>
</qgis>
"""

OUTLINE_QML = """<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.34" styleCategories="Symbology">
  <renderer-v2 type="singleSymbol" symbollevels="0">
    <symbols>
      <symbol type="fill" name="0" alpha="1"><layer class="SimpleFill" enabled="1">
        <prop k="style" v="no"/><prop k="outline_color" v="255,215,0,255"/>
        <prop k="outline_width" v="0.8"/></layer></symbol>
    </symbols>
  </renderer-v2>
</qgis>
"""

CLEAR_QML = """<!DOCTYPE qgis>
<qgis version="3.28">
  <pipe>
    <rasterrenderer type="paletted" band="1" opacity="1" nodataColor="">
      <colorPalette>
        <paletteEntry value="0" color="#ff3cc8" alpha="150" label="0 cloud (dropped)"/>
        <paletteEntry value="1" color="#000000" alpha="0" label="1 clear"/>
      </colorPalette>
    </rasterrenderer>
  </pipe>
</qgis>
"""


# ── init ────────────────────────────────────────────────────────────────────
def init_layers(dates):
    for d in dates:
        path = VC.layer_path(d)
        if os.path.exists(path):
            print(f"  {os.path.relpath(path, HERE)} exists — left untouched (hand work)")
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        B._empty_shapefile(path)
        open(path[:-4] + ".qml", "w", encoding="utf-8").write(CLOUD_QML)
        print(f"  created empty {os.path.relpath(path, HERE)}")

    gpath = os.path.join(HERE, "viirs_grid_box.geojson")
    if os.path.exists(gpath):
        print("  viirs_grid_box.geojson exists — left as is")
        return
    vg = C.viirs_grid()
    feats = []
    for r in range(vg["H"]):
        y1 = vg["y1"] - r * vg["res"]
        for c in range(vg["W"]):
            x0 = vg["x0"] + c * vg["res"]
            feats.append({"type": "Feature",
                          "geometry": mapping(sbox(x0, y1 - vg["res"], x0 + vg["res"], y1)),
                          "properties": {"cell_id": f"{vg['row0'] + r}_{vg['col0'] + c}",
                                         "box_row": r, "box_col": c}})
    json.dump({"type": "FeatureCollection", "features": feats}, open(gpath, "w", encoding="utf-8"))
    open(gpath[:-8] + ".qml", "w", encoding="utf-8").write(GRID_QML)
    print(f"  wrote viirs_grid_box.geojson ({len(feats):,} cells)")


# ── scene IDs ───────────────────────────────────────────────────────────────
def tracking():
    with open(os.path.join(PATCHES, "patch_tracking.csv"), newline="", encoding="utf-8") as f:
        return {r["date"]: r for r in csv.DictReader(f)}


def viirs_info(date, row):
    sat, t = row["viirs_granule"].split("_")               # e.g. j01, t2156398
    files = sorted(os.path.basename(p) for p in glob.glob(os.path.join(
        VIIRS_DIR, f"SVI0[1-5]_{sat}_d{date.replace('-', '')}_{t}_*.h5")))
    start = datetime.datetime.strptime(f"{date} {t[1:7]}", "%Y-%m-%d %H%M%S") \
        + datetime.timedelta(seconds=int(t[7]) / 10)
    return {"viirs_satellite": {"npp": "Suomi NPP", "j01": "NOAA-20", "j02": "NOAA-21"}.get(sat, sat),
            "viirs_granule": row["viirs_granule"], "viirs_start_utc": f"{start:%Y-%m-%d %H:%M:%S}",
            "viirs_gap_min": float(row["viirs_gap_min"]), "viirs_vza": float(row["viirs_vza"]),
            "viirs_files": files}, start


def readme_s2_day(date):
    rd = os.path.join(PATCHES, f"nenana_{date.replace('-', '')}", "README.txt")
    if not os.path.exists(rd):
        return None
    m = re.search(r"SENTINEL-2.*?Acquired\s*:\s*(\d{4}-\d{2}-\d{2})", open(rd, encoding="utf-8").read(), re.S)
    return m.group(1) if m else None


def s2_info(ee, date, landsat_t, viirs_t):
    import add_sentinel as S
    box = ee.Geometry.Rectangle(list(C.BOX))
    on_disk = readme_s2_day(date)
    if on_disk:
        day = on_disk
        sub = (ee.ImageCollection(S.COLLECTION).filterBounds(box)
               .filterDate(day, (datetime.date.fromisoformat(day) + datetime.timedelta(days=1)).isoformat()))
        frac = (sub.mosaic().select("SCL").remap([3, 8, 9, 10], [1, 1, 1, 1], 0)
                .reduceRegion(ee.Reducer.mean(), box, 60, maxPixels=1e9).getInfo().get("remapped"))
    else:
        try:
            best = S._pick_scene(ee, date, 2)
        except SystemExit:
            best = None
        if best is None:
            return {"s2_on_disk": False, "s2_product_ids": "none"}
        day, sub, frac = best["day"], best["col"], best["frac"]
    ids = sub.aggregate_array("PRODUCT_ID").getInfo()
    assert ids, f"{date}: no S2 products on {day}"
    t = datetime.datetime.fromtimestamp(sub.aggregate_min("system:time_start").getInfo() / 1000,
                                        datetime.UTC).replace(tzinfo=None)
    if on_disk:
        assert t.strftime("%Y-%m-%d") == on_disk, f"{date}: S2 day {t:%Y-%m-%d} != README {on_disk}"
    return {"s2_on_disk": bool(on_disk), "s2_product_ids": sorted(set(ids)),
            "s2_tiles": sorted({i.split("_")[5] for i in ids}),
            "s2_acquired_utc": f"{t:%Y-%m-%d %H:%M:%S}",
            "s2_gap_landsat_h": round((t - landsat_t).total_seconds() / 3600, 2),
            "s2_gap_viirs_h": round((t - viirs_t).total_seconds() / 3600, 2),
            "s2_cloud_shadow_box_pct": None if frac is None else round(100 * frac, 1)}


def scene_ids(dates):
    import ee
    import add_sentinel as S
    ee.Initialize(project=S.EE_PROJECT)
    tr = tracking()
    rows = []
    for d in dates:
        row = tr[d]
        lt = datetime.datetime.strptime(row["acquired_utc"], "%Y-%m-%d %H:%M:%S")
        v, vt = viirs_info(d, row)
        rec = {"date": d, "landsat_scene_id": row["scene_id"], "landsat_product_id": row["product_id"],
               "landsat_acquired_utc": row["acquired_utc"], **v}
        print(f"\n{d}: Landsat {row['scene_id']}  VIIRS {row['viirs_granule']} "
              f"({len(v['viirs_files'])} files on disk)")
        rec.update(s2_info(ee, d, lt, vt))
        print(f"  S2: {rec['s2_product_ids']}")
        os.makedirs(os.path.join(HERE, d), exist_ok=True)
        json.dump(rec, open(os.path.join(HERE, d, "scene_ids.json"), "w", encoding="utf-8"), indent=1)
        rows.append(rec)
    path = os.path.join(HERE, "scene_ids.csv")
    old = {}
    if os.path.exists(path):                       # keep rows of dates not rerun
        with open(path, newline="", encoding="utf-8") as f:
            old = {r["date"]: r for r in csv.DictReader(f)}
    cols = ["date", "landsat_scene_id", "landsat_product_id", "landsat_acquired_utc",
            "viirs_satellite", "viirs_granule", "viirs_start_utc", "viirs_gap_min", "viirs_vza",
            "viirs_files", "s2_on_disk", "s2_product_ids", "s2_tiles", "s2_acquired_utc",
            "s2_gap_landsat_h", "s2_gap_viirs_h", "s2_cloud_shadow_box_pct"]
    for r in rows:
        old[r["date"]] = {k: (";".join(r[k]) if isinstance(r.get(k), list) else r.get(k, ""))
                          for k in cols}
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(old[k] for k in sorted(old))
    print(f"\nwrote scene_ids.csv ({len(old)} dates) + <date>/scene_ids.json")


# ── apply ───────────────────────────────────────────────────────────────────
def newest(pattern):
    c = glob.glob(pattern)
    return max(c, key=os.path.getmtime) if c else None


def apply(dates):
    vg = C.viirs_grid()
    ny, nx, res = vg["H"], vg["W"], vg["res"]
    prof = {"driver": "GTiff", "height": ny, "width": nx, "count": 1, "crs": vg["crs"],
            "transform": from_origin(vg["x0"], vg["y1"], res, res), "compress": "deflate",
            "dtype": "uint8", "nodata": None}
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    rows = []
    print(f"{'date':11} {'polys':>5} {'cloudy':>6} {'usable':>6} {'lost':>5} "
          f"{'done':>5} {'done_lost':>9} {'ovr_in_cloud':>12}")
    for d in dates:
        cloud, n_poly = VC.cloud_cells(d, vg)
        out = os.path.join(HERE, d)
        p = os.path.join(out, f"{d}_clear_375m.tif")
        with rasterio.open(p, "w", **prof) as s:
            s.write((~cloud).astype(np.uint8), 1)
        open(p[:-4] + ".qml", "w", encoding="utf-8").write(CLEAR_QML)

        rec = {"date": d, "cloud_polygons": n_poly, "cloudy_cells": int(cloud.sum())}
        st = os.path.join(out, f"{d}_cell_status_375m.tif")
        if os.path.exists(st):                    # not for 2025-07-04
            with rasterio.open(st) as s:
                usable = s.read(1) == 1
            # usable before clouds: select_cells marks cloud as rejected, so add them back
            fr = newest(os.path.join(out, "final", f"{d}_fractions_375m_*.tif"))
            done = np.zeros((ny, nx), bool)
            if fr:
                with rasterio.open(fr) as s:
                    b = {s.descriptions[i]: s.read(i + 1) for i in range(s.count)}
                done = b["done"] > 0
            clear_usable = usable & ~cloud
            boxes = [sbox(vg["x0"] + c * res, vg["y1"] - (r + 1) * res,
                          vg["x0"] + (c + 1) * res, vg["y1"] - r * res)
                     for r, c in zip(*np.nonzero(clear_usable))]
            ol = os.path.join(out, f"{d}_clear_outline")
            json.dump({"type": "FeatureCollection", "features": [{"type": "Feature",
                       "geometry": mapping(unary_union(boxes)) if boxes else None,
                       "properties": {"date": d, "n_cells": len(boxes)}}]},
                      open(ol + ".geojson", "w", encoding="utf-8"))
            open(ol + ".qml", "w", encoding="utf-8").write(OUTLINE_QML)
            n_ov = 0
            ovp = os.path.join(out, "overrides", f"overrides_{d}.shp")
            if os.path.exists(ovp) and MF._read_dbf(ovp[:-4] + ".dbf"):
                cloud_geom = unary_union(VC.read_polygons(d)) if n_poly else None
                if cloud_geom is not None:
                    n_ov = sum(1 for g in MF._read_shp(ovp) if g is not None
                               and shape(g).buffer(0).intersection(cloud_geom).area > 1e-6 * res * res)
            rec.update({"usable_cells": int(usable.sum()), "usable_lost": int((usable & cloud).sum()),
                        "done_cells": int(done.sum()), "done_lost": int((done & cloud).sum()),
                        "override_polys_in_cloud": n_ov,
                        "fractions_checked": os.path.basename(fr) if fr else None})
        rows.append(rec)
        print(f"{d:11} {n_poly:5} {rec['cloudy_cells']:6} {rec.get('usable_cells', '-'):>6} "
              f"{rec.get('usable_lost', '-'):>5} {rec.get('done_cells', '-'):>5} "
              f"{rec.get('done_lost', '-'):>9} {rec.get('override_polys_in_cloud', '-'):>12}")
    print("(usable = current cell_status; if select_cells already ran with the cloud layer, "
          "'lost' is 0 because cloudy cells are already rejected there)")
    rd = os.path.join(HERE, "cloud_runs", stamp)
    os.makedirs(rd)
    json.dump({"script": "make_cloud_layers.py --apply", "rule": "cell cloudy if any polygon "
               "overlaps any part of it (> 1e-6 of the cell)", "dates": rows},
              open(os.path.join(rd, "summary.json"), "w", encoding="utf-8"), indent=1)
    print(f"recorded in cloud_runs/{stamp}/")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="VIIRS cloud layers + scene IDs per date.")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--init", action="store_true")
    g.add_argument("--ids", action="store_true")
    g.add_argument("--apply", action="store_true")
    p.add_argument("--dates", nargs="+", default=DATES)
    a = p.parse_args()
    bad = [d for d in a.dates if d not in DATES]
    if bad:
        raise SystemExit(f"ERROR: unknown date(s) {bad}")
    if a.init:
        init_layers(a.dates)
        scene_ids(a.dates)
    elif a.ids:
        scene_ids(a.dates)
    else:
        apply(a.dates)
