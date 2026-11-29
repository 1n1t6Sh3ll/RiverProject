"""
Cloud-free imagery package (decided 2026-11-28): per date the VIIRS 375 m box, every
Landsat tif and the Sentinel-2 tifs (only the 3 dates that have them), with everything
under a cloudy VIIRS cell removed, plus one scene-ID table. Imagery only: reference
maps / RF runs are left out on purpose (user, 2026-11-28) and get added later.

Cloudy cells come from the hand-drawn viirs_clouds/ layers (viirs_clouds.py: a cell
is cloudy if a polygon covers any part of it). A Landsat / S2 pixel is removed if it
overlaps a cloudy cell at all (same any-part rule).

Removed pixels become:
  float tifs                  NaN (already their nodata)
  uint8 composites (RGB)      0, declared nodata; real 0 values are raised to 1
                              (pictures only: truecolour, swir, 432 ... no data bands)
  water_occurrence (uint8)    255 (already its nodata)

Not included: qa_pixel (never used, see CLAUDE.md), the wide VIIRS images (clouds
were checked only inside the study box), reference maps, RF folders, hand layers.
2025-07-04 = held-out test date (marked in README and scene_ids.csv).

Sources are only read. Refuses to write into an existing folder.

Run from Matus/:
    .venv\\Scripts\\python.exe narrow_rivers\\reference_masks\\export_clear_package.py --out "<OneDrive>\\Share_2026-11-28_cloudfree"
"""

import os, sys, csv, glob, json, shutil, argparse, datetime
import numpy as np
import rasterio

HERE = os.path.dirname(os.path.abspath(__file__))
NR_ROOT = os.path.dirname(HERE)
PATCHES = os.path.join(NR_ROOT, "patches")
sys.path.insert(0, PATCHES)
sys.path.insert(0, HERE)
import patch_config as C
import viirs_clouds as VC
from make_cloud_layers import DATES, HELD_OUT

SKIP = ("_qa_pixel.tif", "_viirs_wide_")


def pixel_cloud(cloud, vg, transform, shape):
    """bool (H, W): pixel overlaps any cloudy VIIRS cell (exact, any grid)."""
    ny, nx, res = vg["H"], vg["W"], vg["res"]
    H, W = shape
    xl = transform.c + np.arange(W) * transform.a
    xr = xl + transform.a
    yt = transform.f + np.arange(H) * transform.e
    yb = yt + transform.e
    c0 = np.floor((xl - vg["x0"]) / res + 1e-9).astype(int)
    c1 = np.floor((xr - vg["x0"]) / res - 1e-9).astype(int)
    r0 = np.floor((vg["y1"] - yt) / res + 1e-9).astype(int)
    r1 = np.floor((vg["y1"] - yb) / res - 1e-9).astype(int)
    out = np.zeros(shape, bool)
    for rr in (r0, r1):
        for cc in (c0, c1):
            okr = (rr >= 0) & (rr < ny)
            okc = (cc >= 0) & (cc < nx)
            sub = np.zeros(shape, bool)
            sub[np.ix_(okr, okc)] = cloud[np.ix_(rr[okr], cc[okc])]
            out |= sub
    return out


def write_masked(src, dst, cloud, vg):
    with rasterio.open(src) as s:
        a, prof, tf, desc = s.read(), s.profile.copy(), s.transform, s.descriptions
    m = pixel_cloud(cloud, vg, tf, a.shape[1:])
    if np.issubdtype(a.dtype, np.floating):
        a[:, m] = np.nan
        prof["nodata"] = np.nan
    elif a.dtype == np.uint8 and prof.get("nodata") is None:
        a[a == 0] = 1            # keep 0 free for nodata (pictures only)
        a[:, m] = 0
        prof["nodata"] = 0
    else:
        a[:, m] = prof["nodata"]
    prof["compress"] = "deflate"
    with rasterio.open(dst, "w", **prof) as d:
        d.write(a)
        for i, t in enumerate(desc, 1):
            if t:
                d.set_band_description(i, t)
    qml = src[:-4] + ".qml"
    if os.path.exists(qml):
        shutil.copy(qml, dst[:-4] + ".qml")
    return int(m.sum()), m.size


def main(out):
    if os.path.exists(out):
        raise SystemExit(f"ERROR: {out} exists — pick a new folder")
    vg = C.viirs_grid()
    os.makedirs(out)
    log = []
    ids = {r["date"]: r for r in csv.DictReader(open(os.path.join(HERE, "scene_ids.csv"),
                                                    encoding="utf-8"))}
    for d in DATES:
        cloud, n_poly = VC.cloud_cells(d, vg)
        patch = os.path.join(PATCHES, f"nenana_{d.replace('-', '')}")
        dd = os.path.join(out, d)
        rec = {"date": d, "cloud_polygons": n_poly, "cloudy_cells": int(cloud.sum()),
               "held_out": d == HELD_OUT, "files": []}
        print(f"== {d}: {n_poly} cloud polygon(s), {int(cloud.sum())} cloudy cells")
        for sub, pat in (("viirs", "*_viirs_375m.tif"), ("landsat", "*.tif"), ("sentinel2", "*_s2_*.tif")):
            os.makedirs(os.path.join(dd, sub), exist_ok=True)
            for src in sorted(glob.glob(os.path.join(patch, pat))):
                name = os.path.basename(src)
                if any(k in name for k in SKIP):
                    continue
                if sub == "landsat" and ("_s2_" in name or "_viirs_" in name):
                    continue
                n, tot = write_masked(src, os.path.join(dd, sub, name), cloud, vg)
                rec["files"].append({"file": f"{sub}/{name}", "masked_px": n, "px": tot})
            if not os.listdir(os.path.join(dd, sub)):
                os.rmdir(os.path.join(dd, sub))
        print(f"   {len(rec['files'])} files")
        log.append(rec)

    cols = list(next(iter(ids.values())).keys())
    s2cols = [c for c in cols if c.startswith("s2_")]
    with open(os.path.join(out, "scene_ids.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["date", "held_out"] + [c for c in cols if c != "date"])
        w.writeheader()
        for d in DATES:
            r = dict(ids[d], held_out="yes" if d == HELD_OUT else "")
            if r.get("s2_on_disk") != "True":         # S2 only where the tifs are in the package
                r.update({c: "" for c in s2cols})
            w.writerow(r)
    json.dump({"script": "export_clear_package.py",
               "made": datetime.datetime.now().isoformat(timespec="seconds"),
               "rule": "VIIRS cell cloudy if a hand-drawn polygon covers any part; a pixel is removed "
                       "if it overlaps a cloudy cell at all", "dates": log},
              open(os.path.join(out, "manifest.json"), "w", encoding="utf-8"), indent=1)
    rows = "\n".join(f"| {r['date']} | {r['cloud_polygons']} | {r['cloudy_cells']} | "
                     + ("held-out test date" if r["held_out"] else "") + " |" for r in log)
    open(os.path.join(out, "README.md"), "w", encoding="utf-8").write(README.format(rows=rows))
    print(f"\nwrote {out}")


README = """# Nenana study box — cloud-free imagery (2026-11-28)

Every VIIRS 375 m cell that had cloud, cloud shadow or haze in the VIIRS image was marked by
hand (a cell counts as cloudy if a drawn polygon covers any part of it) and removed from
everything here. A Landsat or Sentinel-2 pixel is removed if it overlaps a cloudy cell at all.
Imagery only — reference maps and RF runs are added separately.

Per date (`<date>/`):
- `viirs/` — VIIRS I1–I5 + angles on the 375 m Alaska grid, study box only
- `landsat/` — all Landsat 30 m layers of the patch (surface reflectance `sr.tif`, composites,
  indices, thermal, JRC water occurrence)
- `sentinel2/` — Sentinel-2 10 m layers (2023-07-24, 2023-10-04, 2024-06-22 only)

`scene_ids.csv` — Landsat scene/product IDs, VIIRS granule + SVI file names, Sentinel-2
product IDs (only for the 3 dates whose S2 layers are included).

Removed pixels: float layers NaN; 8-bit picture composites 0 (= nodata, real 0 raised to 1);
water occurrence 255.

**2025-07-04 is the held-out test date:** never label it or train on it.
Landsat flies ~45 min before VIIRS, so Landsat can have its own clouds: none were found on
these dates so far.

| date | cloud polygons | cloudy cells (of 10,560) | note |
|---|---|---|---|
{rows}
"""


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Cloud-free imagery package.")
    p.add_argument("--out", required=True)
    main(p.parse_args().out)
