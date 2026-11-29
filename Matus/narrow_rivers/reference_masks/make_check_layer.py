"""
QGIS check layer: where the newest June final map says water but the newest
October final map does NOT carry it as river (water/ice).

Why: the October channel rule only turns ice/snow inside the June channel into
river ice. Pixels the October RF called LAND (or unsure) stay that way, so June-only
corrections (e.g. June override polygons) never reach October. Look at these
against the October imagery and draw October overrides where the channel is
really water or ice.

Values:  1  June water, October LAND      (main thing to check)
         2  June water, October UNSURE
         0  nothing to check (transparent)

Read only: both final maps. Output (overwritten each run, it is a derived view):
  reference_masks/2023-10-04/checks/2023-10-04_check_june_water_oct_land.tif + .qml
  reference_masks/2023-10-04/checks/2023-10-04_check_cells.geojson + .qml
      375 m VIIRS cells holding any pixel to check, with counts -- to navigate

Run from Matus/:
    .venv\\Scripts\\python.exe narrow_rivers\\reference_masks\\make_check_layer.py
"""

import os, sys, json
import numpy as np
import rasterio

HERE = os.path.dirname(os.path.abspath(__file__))
NR_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(NR_ROOT, "patches"))
sys.path.insert(0, os.path.join(NR_ROOT, "classify"))
import patch_config as C
from rf_fractions import _to_fine, SUB

SUMMER, FROZEN = "2024-06-22", "2023-10-04"
WATER, ICE, LAND, UNSURE = 1, 2, 4, 9

QML = """<!DOCTYPE qgis>
<qgis version="3.28">
  <pipe>
    <rasterrenderer type="paletted" band="1" opacity="1" nodataColor="">
      <colorPalette>
        <paletteEntry value="0" color="#000000" alpha="0" label="nothing to check"/>
        <paletteEntry value="1" color="#ff00ff" alpha="255" label="1 June water, October LAND"/>
        <paletteEntry value="2" color="#ffa500" alpha="255" label="2 June water, October unsure"/>
      </colorPalette>
    </rasterrenderer>
  </pipe>
</qgis>
"""

CELLS_QML = """<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.34" styleCategories="Symbology">
  <renderer-v2 type="singleSymbol" symbollevels="0">
    <symbols>
      <symbol type="fill" name="0" alpha="1">
        <layer class="SimpleFill">
          <Option type="Map">
            <Option type="QString" name="style" value="no"/>
            <Option type="QString" name="outline_color" value="255,0,255,255"/>
            <Option type="QString" name="outline_width" value="0.5"/>
          </Option>
        </layer>
      </symbol>
    </symbols>
  </renderer-v2>
</qgis>
"""


def newest_final(date):
    fdir = os.path.join(HERE, date, "final")
    c = [f for f in os.listdir(fdir) if f.startswith(f"{date}_final_") and f.endswith(".tif")]
    if not c:
        raise SystemExit(f"ERROR: no final map in {fdir}")
    return os.path.join(fdir, max(c, key=lambda f: os.path.getmtime(os.path.join(fdir, f))))


def main():
    jp, op = newest_final(SUMMER), newest_final(FROZEN)
    with rasterio.open(jp) as s:
        jun = s.read(1)
    with rasterio.open(op) as s:
        octm, prof, tf = s.read(1), s.profile, s.transform
    if jun.shape != octm.shape:
        raise SystemExit("ERROR: June and October maps are on different grids")

    w = jun == WATER
    chk = np.zeros(octm.shape, np.uint8)
    chk[w & (octm == LAND)] = 1
    chk[w & (octm == UNSURE)] = 2

    out_dir = os.path.join(HERE, FROZEN, "checks")
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, f"{FROZEN}_check_june_water_oct_land")
    prof.update(dtype="uint8", count=1, nodata=None, compress="deflate")
    with rasterio.open(base + ".tif", "w", **prof) as d:
        d.write(chk, 1)
    open(base + ".qml", "w", encoding="utf-8").write(QML)

    # 375 m cells with something to check, for navigation
    vg = C.viirs_grid()
    f1 = _to_fine((chk == 1).astype(np.uint8), tf.c, tf.f, vg, 0)
    f2 = _to_fine((chk == 2).astype(np.uint8), tf.c, tf.f, vg, 0)
    per = lambda a: a.reshape(vg["H"], SUB, vg["W"], SUB).sum(axis=(1, 3)) / 16   # fine -> Landsat px
    n1, n2 = per(f1), per(f2)
    feats, res = [], vg["res"]
    for r, c in zip(*np.nonzero((n1 + n2) > 0)):
        x0, y1 = vg["x0"] + c * res, vg["y1"] - r * res
        feats.append({"type": "Feature",
                      "geometry": {"type": "Polygon", "coordinates": [[
                          [x0, y1], [x0 + res, y1], [x0 + res, y1 - res], [x0, y1 - res], [x0, y1]]]},
                      "properties": {"row": int(r), "col": int(c),
                                     "px_oct_land": round(float(n1[r, c]), 1),
                                     "px_oct_unsure": round(float(n2[r, c]), 1)}})
    feats.sort(key=lambda f: -f["properties"]["px_oct_land"])
    cp = os.path.join(out_dir, f"{FROZEN}_check_cells")
    json.dump({"type": "FeatureCollection", "features": feats}, open(cp + ".geojson", "w"))
    open(cp + ".qml", "w", encoding="utf-8").write(CELLS_QML)

    print(f"  June  : {os.path.relpath(jp, NR_ROOT)}")
    print(f"  Oct   : {os.path.relpath(op, NR_ROOT)}")
    print(f"  to check: {int((chk == 1).sum()):,} px June water / Oct land, "
          f"{int((chk == 2).sum()):,} px June water / Oct unsure, in {len(feats)} VIIRS cells")
    print(f"  wrote {os.path.relpath(base, NR_ROOT)}.tif and {os.path.relpath(cp, NR_ROOT)}.geojson")


if __name__ == "__main__":
    main()
