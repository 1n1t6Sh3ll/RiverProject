"""
Write the 30 m layers behind a water-fraction iteration, next to its 375 m tifs.
Reads the iteration's config.json, so it reproduces exactly what was aggregated.

  water_30m_mask.tif   our water from the iteration's mask(s): 1 water, 0 not water
                       (unsure pixels count as not water, as in build_water_fraction.py),
                       255 outside the Landsat scene
  wf_30m_w<w>.tif      the 30 m value that was area-averaged to 375 m:
                         value = 1 - (1 - occ) * (1 - w) ** k   on target pixels
                         value = occ                            elsewhere
                       target = all water pixels (--mode all) or only those with JRC
                       occurrence <= missed_max % (--mode missed); occ = JRC / 100.
                       -9999 where JRC has no data.
Both on the Landsat 30 m patch grid (EPSG:4326, 0.00027027 deg), same as the masks.
Read only, except the two outputs.

Run from Matus/:
    .venv\\Scripts\\python.exe narrow_rivers\\water_fraction\\export_30m.py --iter iter03 --weight 1
"""

import os, json, argparse
import numpy as np
import rasterio

HERE = os.path.dirname(os.path.abspath(__file__))
NR = os.path.dirname(HERE)

QML_MASK = """<!DOCTYPE qgis>
<qgis version="3.28"><pipe>
  <rasterrenderer type="paletted" band="1" opacity="1" nodataColor="">
    <colorPalette>
      <paletteEntry value="0" color="#ffffff" alpha="0" label="0 not water"/>
      <paletteEntry value="1" color="#0066ff" alpha="255" label="1 our water"/>
    </colorPalette>
  </rasterrenderer></pipe></qgis>
"""
QML_WF = """<!DOCTYPE qgis>
<qgis version="3.28"><pipe>
  <rasterrenderer type="singlebandpseudocolor" band="1" opacity="1" alphaBand="-1">
    <rastershader><colorrampshader colorRampType="INTERPOLATED" classificationMode="1" clip="0">
      <item value="0" color="#ffffff" alpha="0" label="0"/>
      <item value="0.01" color="#c6dbef" alpha="200" label="0.01"/>
      <item value="0.25" color="#6baed6" alpha="230" label="0.25"/>
      <item value="0.5" color="#2171b5" alpha="255" label="0.5"/>
      <item value="1" color="#08306b" alpha="255" label="1"/>
    </colorrampshader></rastershader>
  </rasterrenderer></pipe></qgis>
"""


def main(a):
    d = os.path.join(HERE, a.iter)
    cfg = json.load(open(os.path.join(d, "config.json")))
    with rasterio.open(os.path.join(NR, cfg["jrc"])) as s:
        occ_raw, prof = s.read(1), s.profile
    nodata = occ_raw > 100
    occ = np.where(nodata, 0, occ_raw).astype(np.float32) / 100.0
    k = np.zeros(occ.shape, np.uint8)
    for m in cfg["masks"]:
        with rasterio.open(os.path.join(NR, m)) as s:
            if s.transform != prof["transform"] or s.shape != occ.shape:
                raise SystemExit(f"ERROR: {m} is not on the JRC grid")
            k += (s.read(1) == 1).astype(np.uint8)
    if cfg["mode"] == "missed":
        target = (k > 0) & (occ * 100 <= cfg["missed_max_pct"] + 1e-6)
    else:
        target = k > 0
    w = a.weight
    val = np.where(target, 1.0 - (1.0 - occ) * (1.0 - w) ** k, occ).astype(np.float32)
    val[nodata] = -9999.0

    base = dict(prof, count=1, compress="deflate")
    mask = np.where(nodata, 255, (k > 0).astype(np.uint8)).astype(np.uint8)
    mp = os.path.join(d, "water_30m_mask.tif")
    with rasterio.open(mp, "w", **dict(base, dtype="uint8", nodata=255)) as o:
        o.write(mask, 1)
        o.set_band_description(1, "our water (1) from " + " + ".join(os.path.basename(m) for m in cfg["masks"]))
    open(mp[:-4] + ".qml", "w", encoding="utf-8").write(QML_MASK)
    tag = "w1" if w == 1 else f"w{w:g}".replace(".", "p")
    vp = os.path.join(d, f"wf_30m_{tag}.tif")
    with rasterio.open(vp, "w", **dict(base, dtype="float32", nodata=-9999.0)) as o:
        o.write(val, 1)
        o.set_band_description(1, f"30 m water value, {cfg['formula'].split(';')[0]}, w={w:g}, mode {cfg['mode']}")
    open(vp[:-4] + ".qml", "w", encoding="utf-8").write(QML_WF)
    print(f"{a.iter}: our water {int((k > 0).sum()):,} px, of which {int(target.sum()):,} raised "
          f"(JRC = 0); wrote {os.path.basename(mp)}, {os.path.basename(vp)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="30 m layers behind a water-fraction iteration.")
    p.add_argument("--iter", required=True)
    p.add_argument("--weight", type=float, default=1.0)
    main(p.parse_args())
