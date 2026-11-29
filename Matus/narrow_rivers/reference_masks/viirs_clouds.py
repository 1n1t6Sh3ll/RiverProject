"""
VIIRS cloud cells for one date, from the hand-drawn layer
reference_masks/<date>/viirs_clouds/viirs_clouds_<date>.shp (decided 2026-11-28).

A 375 m cell is CLOUDY when any polygon covers any part of it (overlap > 1e-6 of
the cell, well under 1 m2; a polygon that only touches the cell's edge -- or a
floating-point sliver along it -- does not count). class_id can
be anything. Computed directly on the box's VIIRS grid, so no Landsat map is needed
(2025-07-04 has none). Missing or empty layer -> no cloud.

The layer is only read, never written.
"""

import os, sys
import numpy as np
from shapely.geometry import shape, box as sbox
from shapely.strtree import STRtree

HERE = os.path.dirname(os.path.abspath(__file__))
PATCHES = os.path.join(os.path.dirname(HERE), "patches")
sys.path.insert(0, PATCHES)
import patch_config as C
import make_fractions as MF        # _read_shp, _read_dbf (read-only)


def layer_path(date):
    return os.path.join(HERE, date, "viirs_clouds", f"viirs_clouds_{date}.shp")


def read_polygons(date):
    """Live polygons of the cloud layer (shapely), [] if missing/empty."""
    shp = layer_path(date)
    if not os.path.exists(shp):
        return []
    attrs = MF._read_dbf(shp[:-4] + ".dbf")
    if not attrs:
        return []
    shapes = MF._read_shp(shp)
    if len(shapes) != len(attrs):
        raise SystemExit(f"ERROR: {shp}: .shp and .dbf record counts differ")
    polys = []
    for g, a in zip(shapes, attrs):
        if g is None or a.get("_deleted"):
            continue
        p = shape(g)
        if not p.is_valid:
            p = p.buffer(0)
        if not p.is_empty:
            polys.append(p)
    return polys


def cloud_cells(date, vg=None):
    """bool (ny, nx) on the box's VIIRS grid; True = cloudy. Also returns n polygons."""
    vg = vg or C.viirs_grid()
    ny, nx, res = vg["H"], vg["W"], vg["res"]
    out = np.zeros((ny, nx), bool)
    polys = read_polygons(date)
    if not polys:
        return out, 0
    tree = STRtree(polys)
    min_area = 1e-6 * res * res
    for r in range(ny):
        y1 = vg["y1"] - r * res
        for c in range(nx):
            x0 = vg["x0"] + c * res
            cell = sbox(x0, y1 - res, x0 + res, y1)
            for i in tree.query(cell):
                if polys[i].intersection(cell).area > min_area:
                    out[r, c] = True
                    break
    return out, len(polys)
