"""
Static 375 m water fraction layer: JRC occurrence updated with our water masks.

Method (professor, 2026-11-17):
  * 30 m value = JRC Global Surface Water occurrence as 0-1 (how often the pixel was
    wet over the JRC record, 1984-2021, 38 years).
  * Each of our water masks counts as one extra "wet" observation of weight w:
        value = 1 - (1 - occ) * (1 - w) ** k        (k = number of our masks with water)
    One mask: value = occ + w * (1 - occ).  w = 1/39 = "wet once in the whole period".
    Pixels that are not water in our mask keep their JRC value: we only ADD water.
  * 375 m cell:  wf = sum(value_i * overlap_i) / sum(overlap_i)   (area-weighted mean)
    Overlap is exact: 12.5 Landsat cells per VIIRS cell, done on a 50 x 50 fine grid
    per VIIRS cell (same arithmetic as classify/rf_fractions.py).
  * No fixed cut-off. A weight ladder is built; for each weight we check whether the
    narrow channels JRC misses are "detected" after aggregation (wf rises by at least
    --detect-thr over the JRC-only value).

Our mask codes: 1 water/river = wet; 4 land, 9 unsure = not wet.

Outputs (narrow_rivers/water_fraction/<iter>/):
  wf_375m_alaska_<tag>.tif   FULL Alaska grid (lon -171..-129, lat 54..72, 12432 x 5328,
                             EPSG:4326), our values inside the study box, nodata elsewhere,
                             so it can replace Valentina's layer cell for cell. Only cells
                             fully covered by the 30 m data are written (edge cells keep
                             Valentina's value).
  wf_375m_box_<tag>.tif      box-sized copy for QGIS, band 1 wf, band 2 coverage (0-1)
  *.qml                      styles
  summary.csv                one row per weight
  wf_ladder.png              maps + detection curve
  config.json                inputs and settings
<tag> = jrc (JRC only, the baseline) or w0.026, w0.05, ...

Run from Matus/:
    .venv\\Scripts\\python.exe narrow_rivers\\water_fraction\\build_water_fraction.py --iter iter01
"""

import os, sys, csv, json, math, argparse, datetime
import numpy as np
import rasterio
from rasterio.transform import from_origin

HERE = os.path.dirname(os.path.abspath(__file__))
NR_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(NR_ROOT, "patches"))
sys.path.insert(0, os.path.join(NR_ROOT, "classify"))
import patch_config as C
from rf_fractions import _to_fine, SUB

DEFAULT_MASKS = [os.path.join(NR_ROOT, "reference_masks", "2024-06-22", "final",
                              "2024-06-22_final_2026-11-04.tif")]
DEFAULT_JRC = os.path.join(NR_ROOT, "patches", "nenana_20240622",
                           "2024-06-22_water_occurrence.tif")
DEFAULT_WEIGHTS = [1 / 39, 0.05, 0.1, 0.25, 0.5, 1.0]
WATER = 1
NODATA = -9999.0

WF_QML = """<!DOCTYPE qgis>
<qgis version="3.28">
  <pipe>
    <rasterrenderer type="singlebandpseudocolor" band="1" opacity="1" alphaBand="-1">
      <rastershader><colorrampshader colorRampType="INTERPOLATED" classificationMode="1" clip="0">
        <item value="0" color="#ffffff" alpha="0" label="0"/>
        <item value="0.001" color="#c6dbef" alpha="200" label="trace"/>
        <item value="0.1" color="#6baed6" alpha="230" label="0.1"/>
        <item value="0.3" color="#2171b5" alpha="255" label="0.3"/>
        <item value="1" color="#08306b" alpha="255" label="1"/>
      </colorrampshader></rastershader>
    </rasterrenderer>
  </pipe>
</qgis>
"""


def tag(w):
    return "jrc" if w == 0 else f"w{w:.3f}".rstrip("0").rstrip(".")


def read_on_fine(path, vg, fill):
    with rasterio.open(path) as src:
        a = src.read(1)
        x0, y1 = src.transform.c, src.transform.f
        if abs(src.res[0] - C.LS_RES) > 1e-12 or src.crs.to_epsg() != 4326:
            raise SystemExit(f"ERROR: {path} is not on the Landsat Alaska grid")
        nod = src.nodata
    return _to_fine(a, x0, y1, vg, fill), nod, (x0, y1, a.shape)


def per_cell(a, ny, nx):
    return a.reshape(ny, SUB, nx, SUB).sum(axis=(1, 3))


def cell_area_km2(vg):
    """Area of each 375 m cell row (deg grid -> km2), shape (H, 1)."""
    lat = vg["y1"] - (np.arange(vg["H"]) + 0.5) * vg["res"]
    ew = vg["res"] * 111.320 * np.cos(np.radians(lat))
    ns = vg["res"] * 110.574
    return (ew * ns)[:, None]


def write_tif(path, arr, transform, nodata=NODATA, extra=None):
    bands = [arr] + ([extra] if extra is not None else [])
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1],
                       count=len(bands), dtype="float32", crs="EPSG:4326",
                       transform=transform, nodata=nodata, compress="deflate",
                       predictor=3, tiled=True) as dst:
        for i, b in enumerate(bands, 1):
            dst.write(b.astype("float32"), i)


def main(a):
    out_dir = os.path.join(HERE, a.iter)
    if os.path.exists(out_dir) and not a.overwrite:
        raise SystemExit(f"ERROR: {out_dir} exists -- pick a new --iter or pass --overwrite")
    os.makedirs(out_dir, exist_ok=True)

    vg = C.viirs_grid()
    ny, nx = vg["H"], vg["W"]
    print("=" * 70)
    print(f"Water fraction {a.iter}: JRC occurrence + {len(a.mask)} mask(s)")
    print("  " + C.describe(vg, "VIIRS box: "))

    # JRC occurrence on the fine grid; 255 (no data / outside) -> not covered
    occ_f, jnod, jgrid = read_on_fine(a.jrc, vg, 255)
    covered = occ_f <= 100
    occ = np.where(covered, occ_f, 0).astype(np.float32) / 100.0
    del occ_f

    # k = number of our masks calling the pixel water
    k = np.zeros(occ.shape, np.uint8)
    for m in a.mask:
        mf, _, mgrid = read_on_fine(m, vg, 0)
        if mgrid != jgrid:
            print(f"  NOTE: {os.path.basename(m)} grid differs from JRC grid (handled by fine grid)")
        wet = mf == WATER
        covered &= mf > 0   # 0 = outside the mask
        k += wet
        del mf, wet

    n_cov = per_cell(covered.astype(np.uint16), ny, nx).astype(np.float64)
    coverage = n_cov / SUB ** 2
    full = coverage >= 1.0 - 1e-9
    has_cov = n_cov > 0

    ours = per_cell((k > 0) & covered, ny, nx) > 0                       # cell holds our water
    missed = per_cell((k > 0) & covered & (occ == 0), ny, nx) > 0        # ... water JRC never saw
    area = cell_area_km2(vg) * np.ones((1, nx))

    # which of our wet pixels get the update: all of them, or only those JRC
    # (almost) never saw (--mode missed, occurrence <= --missed-max %)
    if a.mode == "missed":
        target = (k > 0) & (occ * 100 <= a.missed_max + 1e-6)
    else:
        target = k > 0
    missed_px = (k > 0) & covered & (occ == 0)
    missed_frac = per_cell(missed_px.astype(np.uint16), ny, nx) / np.maximum(n_cov, 1)

    def wf_for(w):
        val = np.where(target, 1.0 - (1.0 - occ) * (1.0 - w) ** k, occ) if w > 0 else occ
        s = per_cell(np.where(covered, val, 0).astype(np.float64), ny, nx)
        return np.where(has_cov, s / np.maximum(n_cov, 1), np.nan)

    wf_jrc = wf_for(0.0)
    weights = [0.0] + a.weights
    rows, maps = [], {}
    full_T = from_origin(C.ALASKA_LON_MIN, C.ALASKA_LAT_MAX, vg["res"], vg["res"])
    box_T = from_origin(vg["x0"], vg["y1"], vg["res"], vg["res"])

    for w in weights:
        wf = wf_jrc if w == 0 else wf_for(w)
        maps[w] = wf
        d = wf - wf_jrc
        det = ours & full & (d >= a.detect_thr)
        det_missed = missed & full & (d >= a.detect_thr)
        newly = missed & full & (wf_jrc < a.detect_thr) & (wf >= a.detect_thr)
        rows.append({
            "tag": tag(w), "weight": round(w, 5),
            "cells_full": int(full.sum()),
            "cells_with_our_water": int((ours & full).sum()),
            "cells_with_missed_water": int((missed & full).sum()),
            "detected_our": int(det.sum()),
            "detected_missed": int(det_missed.sum()),
            "detected_missed_pct": round(100 * det_missed.sum() / max(1, (missed & full).sum()), 1),
            "newly_visible": int(newly.sum()),
            "median_rise_missed": round(float(np.median(d[missed & full])), 4) if (missed & full).any() else 0,
            "missed_area_captured_pct": round(100 * float(np.nansum(np.where(full, d, 0) * area))
                                              / max(1e-9, float(np.sum(np.where(full, missed_frac, 0) * area))), 1),
            "water_area_km2": round(float(np.nansum(np.where(full, wf, 0) * area)), 2),
            "mean_wf": round(float(np.nanmean(wf[full])), 4),
        })
        # outputs
        t = tag(w)
        box = np.where(has_cov, wf, NODATA)
        write_tif(os.path.join(out_dir, f"wf_375m_box_{t}.tif"), box, box_T,
                  extra=coverage)
        big = np.full((C.ALASKA_H, C.ALASKA_W), NODATA, np.float32)
        r0, c0 = vg["row0"], vg["col0"]
        big[r0:r0 + ny, c0:c0 + nx] = np.where(full, wf, NODATA)
        write_tif(os.path.join(out_dir, f"wf_375m_alaska_{t}.tif"), big, full_T)
        del big
        for f in (f"wf_375m_box_{t}.qml", f"wf_375m_alaska_{t}.qml"):
            with open(os.path.join(out_dir, f), "w", encoding="utf-8") as fh:
                fh.write(WF_QML)

    with open(os.path.join(out_dir, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader(); wr.writerows(rows)

    print(f"\n  {int(full.sum())} fully covered cells "
          f"({int((has_cov & ~full).sum())} partial edge cells left out of the Alaska matrix)")
    print(f"  cells with our water {rows[0]['cells_with_our_water']}, "
          f"with water JRC never saw {rows[0]['cells_with_missed_water']}")
    print(f"\n  {'tag':8s} {'det.our':>8s} {'det.missed':>11s} {'%':>6s} {'newly':>6s} "
          f"{'med.rise':>9s} {'area km2':>9s} {'missed captured %':>18s}")
    for r in rows:
        print(f"  {r['tag']:8s} {r['detected_our']:8d} {r['detected_missed']:11d} "
              f"{r['detected_missed_pct']:6.1f} {r['newly_visible']:6d} "
              f"{r['median_rise_missed']:9.4f} {r['water_area_km2']:9.2f} {r['missed_area_captured_pct']:18.1f}")

    figure(maps, weights, rows, ours & full, missed & full, vg, a, out_dir)

    cfg = {"iter": a.iter, "created": datetime.datetime.now().isoformat(timespec="seconds"),
           "masks": [os.path.relpath(m, NR_ROOT) for m in a.mask],
           "jrc": os.path.relpath(a.jrc, NR_ROOT), "weights": weights,
           "detect_thr": a.detect_thr, "mode": a.mode, "missed_max_pct": a.missed_max,
           "formula": "value = 1-(1-occ)*(1-w)**k ; wf = sum(value*overlap)/sum(overlap)",
           "alaska_grid": {"lon": [C.ALASKA_LON_MIN, C.ALASKA_LON_MAX],
                           "lat": [C.ALASKA_LAT_MIN, C.ALASKA_LAT_MAX],
                           "W": C.ALASKA_W, "H": C.ALASKA_H, "res": vg["res"]},
           "box_in_alaska": {"row0": vg["row0"], "col0": vg["col0"], "H": ny, "W": nx},
           "nodata": NODATA, "alaska_tif_cells": "fully covered cells only"}
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    print(f"\n  outputs -> {os.path.relpath(out_dir, NR_ROOT)}")


def figure(maps, weights, rows, ours, missed, vg, a, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    lat = vg["y1"] - vg["H"] * vg["res"] / 2
    asp = 1 / math.cos(math.radians(lat))
    ext = [vg["x0"], vg["x0"] + vg["W"] * vg["res"], vg["y1"] - vg["H"] * vg["res"], vg["y1"]]
    cmap = LinearSegmentedColormap.from_list("wf", ["#ffffff", "#c6dbef", "#6baed6",
                                                    "#2171b5", "#08306b"])
    show = [weights[0], weights[1], weights[3], weights[-1]]
    fig, ax = plt.subplots(1, 6, figsize=(22, 7.5),
                           gridspec_kw={"width_ratios": [1, 1, 1, 1, 1, 1.5]})
    for i, w in enumerate(show):
        im = ax[i].imshow(maps[w], cmap=cmap, vmin=0, vmax=0.3, extent=ext, aspect=asp)
        ax[i].set_title("JRC only (Valentina)" if w == 0 else f"JRC + our June mask, w = {w:.3g}",
                        fontsize=10)
    d = maps[weights[1]] - maps[0]
    im2 = ax[4].imshow(np.where(d > 0, d, np.nan), cmap="Reds", vmin=0, vmax=0.05,
                       extent=ext, aspect=asp)
    ax[4].set_title(f"rise over JRC, w = {weights[1]:.3g}", fontsize=10)
    for x in ax[:5]:
        x.tick_params(labelsize=7)
    fig.colorbar(im, ax=ax[:4], orientation="horizontal", fraction=0.04, pad=0.06,
                 label="water fraction (clipped at 0.3)")
    fig.colorbar(im2, ax=ax[4], orientation="horizontal", fraction=0.04, pad=0.06,
                 label="wf rise (clipped at 0.05)")

    ws = [r["weight"] for r in rows[1:]]
    ax[5].plot(ws, [r["detected_missed_pct"] for r in rows[1:]], "o-", color="#d62728",
               label=f"cells with water JRC never saw:\n% with rise >= {a.detect_thr:g}")
    ax[5].plot(ws, [100 * r["detected_our"] / max(1, r["cells_with_our_water"]) for r in rows[1:]],
               "s-", color="#2171b5", label=f"all cells with our water:\n% with rise >= {a.detect_thr:g}")
    ax[5].set_xscale("log"); ax[5].set_ylim(0, 105)
    ax[5].set_xlabel("weight of one extra wet observation (log)")
    ax[5].set_ylabel("% of cells detected"); ax[5].grid(alpha=0.3); ax[5].legend(fontsize=8)
    ax[5].set_title(f"detection vs weight ({rows[0]['cells_with_missed_water']} cells hold "
                    f"water JRC never saw)", fontsize=10)
    fig.suptitle(f"375 m water fraction, {a.iter}: JRC occurrence + our water as extra wet observations",
                 fontsize=12)
    fig.savefig(os.path.join(out_dir, "wf_ladder.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--iter", required=True, help="output folder name, e.g. iter01")
    p.add_argument("--mask", nargs="+", default=DEFAULT_MASKS,
                   help="our water masks (code 1 = water), one per date")
    p.add_argument("--jrc", default=DEFAULT_JRC, help="JRC occurrence tif (0-100, 255 no data)")
    p.add_argument("--weights", nargs="+", type=float, default=DEFAULT_WEIGHTS)
    p.add_argument("--detect-thr", type=float, default=0.01,
                   help="a cell counts as detected if wf rises by at least this over JRC only")
    p.add_argument("--mode", choices=["all", "missed"], default="all",
                   help="all: update every pixel of our water (iter01); missed: only pixels "
                        "with JRC occurrence <= --missed-max %%, the rest keep JRC")
    p.add_argument("--missed-max", type=float, default=0.0,
                   help="--mode missed: JRC occurrence %% at or below which a pixel counts as missed")
    p.add_argument("--overwrite", action="store_true")
    main(p.parse_args())
