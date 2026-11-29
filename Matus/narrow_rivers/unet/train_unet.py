"""
First U-Net on VIIRS: predict per-cell class fractions (river, ice, snow, land)
from the five VIIRS I-bands, trained only on cells you have checked ("done").

THIS IS A PIPELINE TEST. One scene and ~130 checked cells in one corner of the
box are far too little to judge a U-Net; the point is that the chain
VIIRS -> model -> fractions works end to end and is scored honestly.

Training cells = centre inside your done polygon (reference_masks/<date>/done/) AND
  - a usable cell (select_cells.py), or
  - a pure-land cell (no water/ice at all), agreed 2026-11-03: without verified
    land the model never sees "no river"
  and RF-unsure <= --max-unsure, fully inside the box.
Target = the four fractions renormalised over the non-unsure part of the cell.

Split: the grid is cut into blocks of --block x --block cells; 25 % of the blocks
that hold training cells go to TEST (seeded). Neighbouring cells share a block,
so a test cell's neighbours are not in training. The model sees the whole VIIRS
image as input (that is only radiance, no labels); the loss uses train cells only.

Baselines on the same split, so the U-Net numbers can be read:
  mean   always predict the training-set mean fractions
  rf     random forest on the 5 bands of each cell alone (no neighbourhood)

Models (--arch, see models.py): unet, unetpp (U-Net++), cnn (plain 2D CNN).
All archs and both baselines share the same split per seed, so they compare directly.

Experiments (since 2026-11-19): runs/<exp>/, e.g. runs/exp01_oct/. One experiment =
one fixed dataset (targets file, done polygons, cell counts are fingerprinted in
data.json; a call with different data is refused -> start a new number).
  runs/<exp>/<arch>/seed<k>/   config, metrics, model.pt, pred_<date>.tif
                               (f_river f_ice f_snow f_land f_channel), split tif, qml
  runs/<exp>/baselines/seed<k>/  mean + per-cell RF, pred_rf tif
  runs/<exp>/target_<date>.tif   reference fractions + checked mask
  runs/<exp>/summary.csv         mean +- sd over seeds per model
  runs/INDEX.csv                 one line per experiment
exp00 = the first U-Net batch, runs/20261104_*_2023-10-04/ (old layout, left in place).

Multi-date noisy training (2026-11-23, after exp03 found no river on unseen April):
  --train-on all     every covered cell of each training date, target = its reference
                     map (all-season Landsat RF + channel rule, unchecked), minus cells in
                     reference_masks/<date>/exclude/ (cloud, broken RF)
  --norm anchor      VIIRS minus the median of stable land (static water layer == 0) / MAD
  --eval-dates A B   BLIND dates, never trained on (asserted): scored on their own done
                     cells ("checked") and on every covered cell vs their map ("all").
                     Extra baseline "static": the iter03 static water layer as prediction.
  2025-07-04 is refused anywhere.

Run from Matus/:
    .venv\\Scripts\\python.exe narrow_rivers\\unet\\train_unet.py --exp exp01_oct --note "..."
"""

import os, sys, json, argparse, datetime, time
import numpy as np
import rasterio
from rasterio.transform import from_origin

HERE = os.path.dirname(os.path.abspath(__file__))
NR_ROOT = os.path.dirname(HERE)
PATCHES = os.path.join(NR_ROOT, "patches")
REF = os.path.join(NR_ROOT, "reference_masks")
sys.path.insert(0, PATCHES)
sys.path.insert(0, os.path.join(NR_ROOT, "classify"))
import patch_config as C
import extract_samples as EX          # label_rasters (read-only)
import make_fractions as MF           # _read_dbf (read-only)

BANDS = ["I1", "I2", "I3", "I4", "I5"]
CLASS_NAMES = ["river", "ice", "snow", "land"]


class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, *a):
        msg = " ".join(str(x) for x in a)
        print(msg)
        self.f.write(msg + "\n")
        self.f.flush()


# ── data ─────────────────────────────────────────────────────────────────────

HELD_OUT = "2025-07-04"       # CLAUDE.md: never trained on, never evaluated here
STATIC = os.path.join(NR_ROOT, "water_fraction", "iter03", "wf_375m_box_w1.tif")


def static_layer():
    """Static 375 m water fraction (JRC + our water, iter03) and its coverage."""
    with rasterio.open(STATIC) as s:
        return s.read(1), s.read(2)


def viirs(date, norm="zscore"):
    """norm (no labels involved either way):
    zscore  per image and band: minus mean, divided by sd (exp00-03). Moves the
            river's values whenever the landscape changes (snow, bare land).
    anchor  per image and band: minus the median over STABLE LAND = cells the static
            water layer says were never water (JRC 0 and not in our maps), divided
            by their MAD. 'Typical land' = 0 on every date, so the river is read
            relative to its surroundings. Added 2026-11-23."""
    p = os.path.join(PATCHES, f"nenana_{date.replace('-', '')}", f"{date}_viirs_375m.tif")
    with rasterio.open(p) as s:
        d = list(s.descriptions)
        x = np.stack([s.read(d.index(b) + 1) for b in BANDS]).astype(np.float32)
    if norm == "anchor":
        wf, cov = static_layer()
        land = (wf == 0) & (cov >= 0.999) & np.isfinite(x).all(0)
        med = np.median(x[:, land], axis=1)[:, None, None]
        mad = 1.4826 * np.median(np.abs(x[:, land] - med[:, :, 0]), axis=1)[:, None, None] + 1e-6
        x = (x - med) / mad
    else:
        m = np.nanmean(x, axis=(1, 2), keepdims=True)
        sd = np.nanstd(x, axis=(1, 2), keepdims=True) + 1e-6
        x = (x - m) / sd
    return np.nan_to_num(x, nan=0.0)


EXPORT_SUFFIX = None     # set from --export-suffix (g08 / g06 map variants, 2026-11-24)


def latest_export(date, suffix=None):
    """Newest fractions export of a date. With a suffix (e.g. g06), the newest export
    ending in _<suffix>.tif if the date has one -- dates without variants (June,
    October, the blind date) fall back to their newest export."""
    suffix = suffix or EXPORT_SUFFIX
    fdir = os.path.join(REF, date, "final")
    # newest by write time, not by name: "_2026-11-19.tif" sorts before "_2026-11-19_2119.tif"
    cands = sorted((f for f in os.listdir(fdir)
                    if f.startswith(f"{date}_fractions_375m_") and f.endswith(".tif")),
                   key=lambda f: os.path.getmtime(os.path.join(fdir, f)))
    if suffix and any(f.endswith(f"_{suffix}.tif") for f in cands):
        cands = [f for f in cands if f.endswith(f"_{suffix}.tif")]
    elif suffix is None and any(f.endswith(("_g08.tif", "_g06.tif")) for f in cands):
        raise SystemExit(f"ERROR: {date} has map variants (g08/g06) -- pass --export-suffix")
    if not cands:
        raise SystemExit(f"ERROR: no fractions export in {fdir} — run apply_overrides.py")
    return os.path.join(fdir, cands[-1])


def outside_mask(b, checked, max_unsure):
    """Cells NOT checked by hand but fully inside Landsat with little unsure:
    scored against the (unchecked, RF-based) reference to catch models that only
    work where they were trained. Added 2026-11-22 after exp02 predicted ~0.4
    river on land everywhere outside the done areas."""
    f = np.stack([b["f_river"], b["f_ice"], b["f_snow"], b["f_land"]])
    covered = (f.sum(0) + b["f_unsure"]) > 0.999
    return covered & ~checked & (b["f_unsure"] <= max_unsure) & (f.sum(0) > 0)


def read_export(fpath):
    with rasterio.open(fpath) as s:
        return {s.descriptions[i]: s.read(i + 1) for i in range(s.count)}


def targets(date, max_unsure, log, done_date=None, train_on="checked"):
    """done_date: take the done polygons of another date (read-only), e.g. June
    trained on October's checked areas. Default: the date's own done layer.
    train_on "all" (2026-11-23, noisy multi-date training): train on every covered
    cell with little unsure, minus exclude cells -- the (unchecked) reference map
    is the target; "outside" is then empty.
    Returns t, train, usable, info, outside (see outside_mask), perfect, allcells
    (= every covered cell with little unsure, minus exclude; the eval 'all' score).
    VIIRS cloud cells (export band 'cloud', 2026-11-28) are removed from every mask,
    in both modes; exports without the band count as cloud-free."""
    done_date = done_date or date
    vg = C.viirs_grid()
    ny, nx, res = vg["H"], vg["W"], vg["res"]
    fpath = latest_export(date)
    with rasterio.open(fpath) as s:
        b = {s.descriptions[i]: s.read(i + 1) for i in range(s.count)}
    with rasterio.open(os.path.join(REF, date, f"{date}_cell_status_375m.tif")) as s:
        status = s.read(1)
    with rasterio.open(os.path.join(REF, date, f"{date}_base_water.tif")) as s:
        shape, tf = s.shape, s.transform
    dshp = os.path.join(REF, done_date, "done", f"done_{done_date}.shp")
    if os.path.exists(dshp) and MF._read_dbf(dshp[:-4] + ".dbf"):
        done_r, _, polys = EX.label_rasters(dshp, shape, tf)
    else:                                               # empty done layer
        done_r, polys = np.zeros(shape, np.uint8), []
    rc = ((vg["y1"] - (np.arange(ny) + 0.5) * res - tf.f) / tf.e).astype(int)
    cc = (((vg["x0"] + (np.arange(nx) + 0.5) * res) - tf.c) / tf.a).astype(int)
    R, Cc = np.meshgrid(np.clip(rc, 0, shape[0] - 1), np.clip(cc, 0, shape[1] - 1), indexing="ij")
    done_val = done_r[R, Cc]
    inside = done_val > 0

    f = np.stack([b["f_river"], b["f_ice"], b["f_snow"], b["f_land"]])
    covered = (f.sum(0) + b["f_unsure"]) > 0.999          # fully inside Landsat
    known = f.sum(0)
    usable = status == 1
    pure_land = (status == 0) & covered
    excl = b["exclude"] > 0 if "exclude" in b else np.zeros((ny, nx), bool)
    cloud = b["cloud"] > 0 if "cloud" in b else np.zeros((ny, nx), bool)
    allcells = covered & (b["f_unsure"] <= max_unsure) & (known > 0) & ~excl & ~cloud
    train = (inside & (usable | pure_land) & (b["f_unsure"] <= max_unsure) & (known > 0)
             & ~cloud & ~excl)          # exclude/ now applies in checked mode too (2026-11-28)
    t = f / np.maximum(known, 1e-9)
    if train_on == "all":
        n_chk = int(train.sum())
        train = allcells
        info = {"targets": os.path.relpath(fpath, NR_ROOT).replace("\\", "/"),
                "train_on": "all", "done_polygons": len(polys), "checked_cells": int(train.sum()),
                "checked_with_channel": int((train & ((f[0] + f[1]) > 0)).sum()),
                "checked_pure_land": int((train & ((f[0] + f[1]) == 0)).sum()),
                "excluded_cells": int(excl.sum()), "of_which_hand_checked": n_chk}
        if cloud.any():           # key only when present: old data.json fingerprints stay valid
            info["cloud_cells"] = int(cloud.sum())
        log(f"  {date}: targets from {os.path.relpath(fpath, NR_ROOT)} -- ALL covered cells "
            f"(noisy reference): {int(train.sum())} cells, "
            f"{info['checked_with_channel']} with river/ice; {int(excl.sum())} excluded; "
            f"{n_chk} of them hand-checked")
        return (t.astype(np.float32), train, usable, info, np.zeros_like(train), train.copy(),
                allcells)
    log(f"  {date}: targets from {os.path.relpath(fpath, NR_ROOT)}; {len(polys)} done polygon(s)"
        + (f" from {done_date}" if done_date != date else ""))
    log(f"  checked cells: {int(train.sum())} = {int((train & usable).sum())} with river/ice "
        f"+ {int((train & pure_land).sum())} pure land")
    info = {"targets": os.path.relpath(fpath, NR_ROOT).replace("\\", "/"),
            "done_polygons": len(polys), "checked_cells": int(train.sum()),
            "checked_with_channel": int((train & usable).sum()),
            "checked_pure_land": int((train & pure_land).sum())}
    if cloud.any():
        info["cloud_cells"] = int(cloud.sum())
        log(f"  {int(cloud.sum())} VIIRS cloud cells left out")
    # done polygons with class_id 1 = "ready but not perfect" (user, 2026-11-22);
    # any other class_id = perfect. All are trained on; the test is also scored on
    # perfect cells only, to see whether imperfect answers distort the score.
    perfect = train & (done_val != 1)
    if (train & ~perfect).any():
        info["checked_perfect"] = int(perfect.sum())
        log(f"  of these: {int(perfect.sum())} in perfect done polygons, "
            f"{int((train & ~perfect).sum())} in 'not perfect' (class_id 1)")
    outside = outside_mask(b, train, max_unsure) & ~cloud
    log(f"  outside cells (not checked, scored vs unchecked reference): {int(outside.sum())}")
    return t.astype(np.float32), train, usable, info, outside, perfect, allcells


def block_split(train, block, seed, test_frac, channel):
    ny, nx = train.shape
    bid = (np.arange(ny)[:, None] // block) * 1000 + (np.arange(nx)[None, :] // block)
    blocks = np.unique(bid[train])
    rng = np.random.default_rng(seed)
    # several seeded draws; keep the one whose test share of channel cells is
    # closest to test_frac (so the test set is not all land by accident)
    best, best_err = None, 9
    for _ in range(200):
        pick = rng.choice(blocks, size=max(1, int(round(test_frac * len(blocks)))), replace=False)
        te = train & np.isin(bid, pick)
        n_ch = (channel & train).sum()
        err = abs((te & channel).sum() / max(n_ch, 1) - test_frac) \
            + abs(te.sum() / train.sum() - test_frac)
        if err < best_err:
            best, best_err = te, err
    return train & ~best, best



# ── scoring ──────────────────────────────────────────────────────────────────

def score(pred, t, m, channel):
    """pred, t: (4, H, W) fractions; m: cells to score."""
    out = {"n_cells": int(m.sum()), "n_channel_cells": int((m & channel).sum())}
    if not m.any():                     # e.g. no outside cells when training on all cells
        out.update({k: None for k in METRIC_KEYS})
        return out
    for i, nm in enumerate(CLASS_NAMES):
        out[f"mae_{nm}"] = float(np.abs(pred[i][m] - t[i][m]).mean())
    pc, tc = pred[0] + pred[1], t[0] + t[1]
    out["mae_channel"] = float(np.abs(pc[m] - tc[m]).mean())
    mc = m & channel
    out["mae_channel_on_channel_cells"] = float(np.abs(pc[mc] - tc[mc]).mean()) if mc.any() else None
    ml = m & ~channel
    out["false_channel_on_land_cells"] = float(pc[ml].mean()) if ml.any() else None
    if mc.sum() > 2:
        out["r_channel"] = float(np.corrcoef(pc[m], tc[m])[0, 1])
    return out


def show(log, name, s):
    if s["mae_channel"] is None:
        log(f"    {name:6} no cells to score")
        return
    log(f"    {name:6} channel MAE {s['mae_channel']:.3f} (on river cells "
        f"{s['mae_channel_on_channel_cells'] if s['mae_channel_on_channel_cells'] is None else round(s['mae_channel_on_channel_cells'], 3)}, "
        f"false channel on land {s['false_channel_on_land_cells'] if s['false_channel_on_land_cells'] is None else round(s['false_channel_on_land_cells'], 3)})"
        f"  r {s.get('r_channel', float('nan')):.2f} | MAE river {s['mae_river']:.3f} "
        f"ice {s['mae_ice']:.3f} snow {s['mae_snow']:.3f} land {s['mae_land']:.3f}")


def write_tif(path, arrs, names, dtype="float32"):
    vg = C.viirs_grid()
    with rasterio.open(path, "w", driver="GTiff", height=vg["H"], width=vg["W"], count=len(arrs),
                       dtype=dtype, crs=vg["crs"],
                       transform=from_origin(vg["x0"], vg["y1"], vg["res"], vg["res"]),
                       compress="deflate") as d:
        for i, (a, n) in enumerate(zip(arrs, names), 1):
            d.write(a.astype(dtype), i)
            d.set_band_description(i, n)


PRED_QML = """<!DOCTYPE qgis>
<qgis version="3.28">
  <pipe>
    <rasterrenderer type="singlebandpseudocolor" band="5" opacity="1" alphaBand="-1">
      <rastershader><colorrampshader colorRampType="INTERPOLATED" classificationMode="1" clip="0">
        <item value="0" color="#ffffff" alpha="0" label="0"/>
        <item value="0.05" color="#c6dbef" alpha="200" label="0.05"/>
        <item value="0.2" color="#6baed6" alpha="230" label="0.2"/>
        <item value="0.5" color="#2171b5" alpha="255" label="0.5"/>
        <item value="1" color="#08306b" alpha="255" label="1"/>
      </colorrampshader></rastershader>
    </rasterrenderer>
  </pipe>
</qgis>
"""

SPLIT_QML = """<!DOCTYPE qgis>
<qgis version="3.28">
  <pipe>
    <rasterrenderer type="paletted" band="1" opacity="1" nodataColor="">
      <colorPalette>
        <paletteEntry value="0" color="#000000" alpha="0" label="not used"/>
        <paletteEntry value="1" color="#2ca02c" alpha="170" label="1 train"/>
        <paletteEntry value="2" color="#ff7f0e" alpha="200" label="2 test"/>
      </colorPalette>
    </rasterrenderer>
  </pipe>
</qgis>
"""




# ── experiment bookkeeping ───────────────────────────────────────────────────
# runs/<exp>/                  one experiment = one fixed dataset + split settings
#   data.json                  fingerprint; a later call with different data is refused
#   target_<date>.tif          reference fractions + checked-cell mask, per date
#   baselines/seed<k>/         mean + per-cell RF on the same split, pred_rf + split tifs
#   <arch>/seed<k>/            config, metrics, model.pt, pred + split tifs per date
#   summary.csv                every arch and baseline, mean +- sd over seeds
#                              (pooled over dates, plus per-date channel MAE columns)
#   log_<stamp>.txt            console log of each call
# runs/INDEX.csv               one line per experiment (exp00 = the 11-04 U-Net batch)
#
# Several dates (--date A B): one model sees all dates every step (batch = dates,
# each image standardised on itself). The test blocks are drawn from --split-from
# (default: first date) exactly as a one-date run would draw them, and the SAME
# blocks are held out on every date -- so nothing seen in training on one date is
# tested on another, and the --split-from test cells match the one-date experiment.

EXP00 = {"exp": "exp00_oct_first_unet", "date": "2023-10-04",
         "data": "fractions_375m_2026-11-04; geoloc filter ON; 1 done polygon",
         "checked_cells": 131, "checked_with_channel": 42, "checked_pure_land": 89,
         "archs": "unet", "seeds": 5,
         "note": "first U-Net, left in place: runs/20261104_*_2023-10-04",
         "test_mae_channel_mean": 0.212, "test_mae_channel_rf": 0.138,
         "test_mae_channel_unet": 0.094, "test_mae_channel_unetpp": "",
         "test_mae_channel_cnn": "",
         "outside_mae_channel_rf": "", "outside_mae_channel_unet": "not measured",
         "outside_mae_channel_unetpp": "", "outside_mae_channel_cnn": "",
         "blind_checked_mae_channel": ""}
ARCH_DIRS = ("unet", "unetpp", "cnn")
METRIC_KEYS = ("mae_channel", "mae_channel_on_channel_cells", "false_channel_on_land_cells",
               "r_channel", "mae_river", "mae_ice", "mae_snow", "mae_land")
OUTSIDE_KEYS = ("mae_channel", "mae_channel_on_channel_cells", "false_channel_on_land_cells",
                "r_channel")


def fingerprint(a, infos):
    if (len(a.date) == 1 and not a.done_from and a.norm == "zscore"
            and a.train_on == "checked" and not a.eval_dates):   # one-date format (exp01)
        return {"date": a.date[0], "max_unsure": a.max_unsure, "block": a.block,
                **infos[a.date[0]]}
    tot = lambda k: sum(i[k] for i in infos.values())
    extra = {}                          # only when used, so older experiments still match
    if a.norm != "zscore":
        extra["norm"] = a.norm
    if a.train_on != "checked":
        extra["train_on"] = a.train_on
    if a.eval_dates:
        extra["eval_dates"] = a.eval_dates
    return {**extra, "date": " + ".join(a.date), "dates": a.date, "max_unsure": a.max_unsure,
            "block": a.block, "done_from": a.done_from, "split_from": a.split_from,
            "targets": " + ".join(os.path.basename(i["targets"]) for i in infos.values()),
            "done_polygons": infos[a.date[0]]["done_polygons"],
            "checked_cells": tot("checked_cells"),
            "checked_with_channel": tot("checked_with_channel"),
            "checked_pure_land": tot("checked_pure_land"), "by_date": infos}


def summarise(exp_dir):
    """Every seed of every arch/baseline -> summary.csv; returns the rows."""
    import csv
    vals = {}
    for g in ("baselines",) + ARCH_DIRS:
        gdir = os.path.join(exp_dir, g)
        if not os.path.isdir(gdir):
            continue
        for sd in sorted(os.listdir(gdir)):
            mp = os.path.join(gdir, sd, "metrics.json")
            if os.path.exists(mp):
                for model, m in json.load(open(mp)).items():
                    vals.setdefault(model, []).append(m)
    rows = []
    for model, ms in vals.items():
        row = {"model": model, "seeds": len(ms)}
        for k in METRIC_KEYS:
            v = [m["test"][k] for m in ms if m["test"].get(k) is not None]
            row[f"{k}_mean"] = round(float(np.mean(v)), 4) if v else ""
            row[f"{k}_sd"] = round(float(np.std(v)), 4) if v else ""
        for k in ("mae_channel", "mae_channel_on_channel_cells", "n_cells"):   # perfect test cells
            v = [m["test_perfect"][k] for m in ms if m.get("test_perfect", {}).get(k) is not None]
            if v:
                row[f"test_perfect_{k}_mean"] = round(float(np.mean(v)), 4)
        for k in OUTSIDE_KEYS:                          # cells outside the done areas
            v = [m["outside"][k] for m in ms if m.get("outside", {}).get(k) is not None]
            row[f"outside_{k}_mean"] = round(float(np.mean(v)), 4) if v else ""
        for d in ms[0].get("outside_by_date", {}):
            v = [m["outside_by_date"][d]["mae_channel"] for m in ms
                 if m["outside_by_date"][d].get("mae_channel") is not None]
            row[f"outside_{d}_mae_channel_mean"] = round(float(np.mean(v)), 4) if v else ""
        for d in ms[0].get("test_by_date", {}):
            for k in ("mae_channel", "mae_channel_on_channel_cells"):
                v = [m["test_by_date"][d][k] for m in ms
                     if m["test_by_date"][d].get(k) is not None]
                row[f"{d}_{k}_mean"] = round(float(np.mean(v)), 4) if v else ""
        for d in ms[0].get("eval", {}):                 # blind dates, never trained on
            for part in ("checked", "all"):
                for k in ("mae_channel", "mae_channel_on_channel_cells",
                          "false_channel_on_land_cells", "n_cells"):
                    v = [m["eval"][d][part][k] for m in ms
                         if m["eval"][d][part].get(k) is not None]
                    row[f"blind_{d}_{part}_{k}_mean"] = round(float(np.mean(v)), 4) if v else ""
        rows.append(row)
    if rows:
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(os.path.join(exp_dir, "summary.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, restval="")
            w.writeheader(); w.writerows(rows)
    return rows


def update_index():
    """Rewrite runs/INDEX.csv from every experiment folder, exp00 first."""
    import csv
    root = os.path.join(HERE, "runs")
    lines = [EXP00]
    for e in sorted(os.listdir(root)):
        ed, dj = os.path.join(root, e), os.path.join(root, e, "data.json")
        if not (e.startswith("exp") and os.path.exists(dj)):
            continue
        data = json.load(open(dj))
        rows = {r["model"]: r for r in summarise(ed)}
        extra = ""
        if data.get("done_from"):
            extra += f"; done areas from {data['done_from']}"
        if data.get("split_from"):
            extra += f"; split from {data['split_from']}"
        line = {"exp": e, "date": data["date"],
                "data": f"{os.path.basename(data['targets'])}; {data['done_polygons']} done "
                        f"polygon(s); max_unsure {data['max_unsure']}{extra}",
                "checked_cells": data["checked_cells"],
                "checked_with_channel": data["checked_with_channel"],
                "checked_pure_land": data["checked_pure_land"],
                "archs": " ".join(d for d in ARCH_DIRS if os.path.isdir(os.path.join(ed, d))),
                "seeds": rows.get("mean", {}).get("seeds", ""),
                "note": data.get("note", ""),
                "test_mae_channel_mean": rows.get("mean", {}).get("mae_channel_mean", ""),
                "test_mae_channel_rf": rows.get("rf", {}).get("mae_channel_mean", "")}
        for ar in ARCH_DIRS:
            line[f"test_mae_channel_{ar}"] = rows.get(ar, {}).get("mae_channel_mean", "")
        for ar in ("rf",) + ARCH_DIRS:
            line[f"outside_mae_channel_{ar}"] = rows.get(ar, {}).get("outside_mae_channel_mean", "")
        bl = []
        for d in data.get("eval_dates", []):
            bl.append(f"{d}: " + ", ".join(
                f"{m} {rows[m].get(f'blind_{d}_checked_mae_channel_mean', '')}"
                for m in ("mean", "static", "rf") + ARCH_DIRS if m in rows))
        line["blind_checked_mae_channel"] = "; ".join(bl)
        if data.get("norm"):
            line["data"] += f"; norm {data['norm']}"
        lines.append(line)
    with open(os.path.join(root, "INDEX.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(EXP00))
        w.writeheader(); w.writerows(lines)


# ── splitting and scoring over several dates ─────────────────────────────────

def block_ids(shape, block):
    ny, nx = shape
    return (np.arange(ny)[:, None] // block) * 1000 + (np.arange(nx)[None, :] // block)


def shared_split(cells, t, dates, split_from, block, seed):
    """Draw test blocks on split_from (identical to a one-date run), hold them
    out on every date. Returns {date: (train, test)}."""
    ch = (t[split_from][0] + t[split_from][1]) > 0
    _, te_ref = block_split(cells[split_from], block, seed, 0.25, ch)
    bid = block_ids(te_ref.shape, block)
    test_blocks = np.isin(bid, np.unique(bid[te_ref]))
    return {d: (cells[d] & ~test_blocks, cells[d] & test_blocks) for d in dates}


def score_all(pred, t, masks, channel, dates):
    """Pooled score over dates (images side by side) + one score per date."""
    cat = lambda dct: np.concatenate([dct[d] for d in dates], axis=-1)
    pooled = score(cat(pred), cat(t), cat(masks), cat(channel))
    return pooled, {d: score(pred[d], t[d], masks[d], channel[d]) for d in dates}


# ── training ─────────────────────────────────────────────────────────────────

def train_one(torch, arch, X, T, M, a, seed, log):
    """X (D,5,H,W), T (D,4,H,W), M (D,1,H,W) tensors, D = dates. Returns net, pred (D,4,H,W)."""
    from models import build
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = build(torch, arch, 5, 4, w=a.width)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-3)
    log(f"  {arch}: width {a.width}, {sum(p.numel() for p in net.parameters()):,} parameters, "
        f"{a.epochs} steps, lr {a.lr}")
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        net.train()
        xb, tb, mb = X, T, M
        if np.random.rand() < 0.5:                       # flips only: cells are not square,
            xb, tb, mb = xb.flip(-1), tb.flip(-1), mb.flip(-1)   # so no 90-degree rotation
        if np.random.rand() < 0.5:
            xb, tb, mb = xb.flip(-2), tb.flip(-2), mb.flip(-2)
        logp = torch.log_softmax(net(xb), 1)
        loss = -(tb * logp).sum(1, keepdim=True)         # soft cross-entropy per cell
        loss = (loss * mb).sum() / mb.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if ep % max(1, a.epochs // 5) == 0 or ep == 1:
            log(f"    step {ep:5d}  train loss {loss.item():.4f}  ({time.time() - t0:.0f} s)")
    net.eval()
    with torch.no_grad():
        pred = torch.softmax(net(X), 1).numpy()
    return net, pred


def show_dates(log, name, by_date):
    for d, s in by_date.items():
        oc = s["mae_channel_on_channel_cells"]
        log(f"      {name:6} {d}: channel MAE {s['mae_channel']:.3f}"
            + (f", on river cells {oc:.3f}" if oc is not None else ""))


def show_eval(log, name, ev):
    """ev = {date: {"checked": score, "all": score}} on dates never trained on."""
    for d, e in ev.items():
        c, al = e["checked"], e["all"]
        fmt = lambda v: "  -  " if v is None else f"{v:.3f}"
        log(f"      {name:6} BLIND {d}: checked cells ({c['n_cells']}) channel MAE "
            f"{fmt(c['mae_channel'])}, on river cells {fmt(c['mae_channel_on_channel_cells'])}"
            f" | all cells vs reference map ({al['n_cells']}) {fmt(al['mae_channel'])}")


def show_outside(log, name, s):
    if s["mae_channel"] is None:
        return
    fl = s["false_channel_on_land_cells"]
    log(f"      {name:6} OUTSIDE done areas ({s['n_cells']} cells): channel MAE "
        f"{s['mae_channel']:.3f}" + (f", false channel on land {fl:.3f}" if fl is not None else ""))


def rescore_outside(exp):
    """Add the outside score to an experiment trained before it existed, from its
    saved predictions. Uses the experiment's OWN checked cells (band 'checked' of
    target_<date>.tif) and the fractions export it was trained on."""
    exp_dir = os.path.join(HERE, "runs", exp)
    data = json.load(open(os.path.join(exp_dir, "data.json")))
    dates = data.get("dates") or [data["date"]]
    exports = ([data["by_date"][d]["targets"] for d in dates] if "by_date" in data
               else [data["targets"]])
    t, outside, channel = {}, {}, {}
    for d, ex in zip(dates, exports):
        with rasterio.open(os.path.join(exp_dir, f"target_{d}.tif")) as s:
            tb = s.read()
        t[d], checked = tb[:4], tb[5] > 0
        outside[d] = outside_mask(read_export(os.path.join(NR_ROOT, ex)), checked, data["max_unsure"])
        channel[d] = (t[d][0] + t[d][1]) > 0
        print(f"  {d}: {int(outside[d].sum())} outside cells (reference {os.path.basename(ex)})")
    groups = [("baselines", ("rf", "mean"))] + [(a, (a,)) for a in ARCH_DIRS]
    for g, models in groups:
        gdir = os.path.join(exp_dir, g)
        if not os.path.isdir(gdir):
            continue
        for sd in sorted(os.listdir(gdir)):
            mp = os.path.join(gdir, sd, "metrics.json")
            m = json.load(open(mp))
            for model in models:
                if model == "mean":                  # constant = mean of the train cells
                    tr = {}
                    for d in dates:
                        with rasterio.open(os.path.join(gdir, sd, f"split_{d}.tif")) as s:
                            tr[d] = s.read(1) == 1
                    mean_t = np.concatenate([t[d][:, tr[d]] for d in dates], axis=1).mean(1)
                    pred = {d: np.broadcast_to(mean_t[:, None, None], t[d].shape) for d in dates}
                else:
                    fn = "pred_rf_{}.tif" if model == "rf" else "pred_{}.tif"
                    pred = {}
                    for d in dates:
                        with rasterio.open(os.path.join(gdir, sd, fn.format(d))) as s:
                            pred[d] = s.read()[:4]
                p_out, by_out = score_all(pred, t, outside, channel, dates)
                m[model]["outside"], m[model]["outside_by_date"] = p_out, by_out
            json.dump(m, open(mp, "w"), indent=1)
    rows = summarise(exp_dir)
    update_index()
    print(f"  {exp}: OUTSIDE channel MAE / false channel on land (mean of seeds), test MAE for comparison")
    for r in rows:
        print(f"    {r['model']:7s} {r['outside_mae_channel_mean']:.3f} / "
              f"{r['outside_false_channel_on_land_cells_mean']:.3f}   (test {r['mae_channel_mean']:.3f})")


# ── main ─────────────────────────────────────────────────────────────────────

def main(a):
    import torch
    torch.set_num_threads(min(8, torch.get_num_threads()))
    a.split_from = a.split_from or a.date[0]
    if a.split_from not in a.date:
        raise SystemExit("ERROR: --split-from must be one of --date")
    dates = a.date
    if HELD_OUT in dates + a.eval_dates + a.predict_dates:
        raise SystemExit(f"ERROR: {HELD_OUT} is the held-out test date -- never used here")
    if set(a.eval_dates) & set(dates):
        raise SystemExit(f"ERROR: blind eval dates {sorted(set(a.eval_dates) & set(dates))} "
                         f"are also training dates")
    exp_dir = os.path.join(HERE, "runs", a.exp)
    os.makedirs(exp_dir, exist_ok=True)
    log = Tee(os.path.join(exp_dir, f"log_{datetime.datetime.now():%Y%m%d_%H%M%S}.txt"))
    log(f"Experiment {a.exp} - {' + '.join(dates)}, archs {' '.join(a.arch)}, seeds {a.seeds}"
        + (f", done areas from {a.done_from}" if a.done_from else "")
        + (f", split from {a.split_from}" if len(dates) > 1 else ""))

    log(f"  VIIRS normalisation: {a.norm}; training on {a.train_on} cells"
        + (f"; BLIND eval dates (never trained on): {' '.join(a.eval_dates)}" if a.eval_dates else ""))
    x, t, cells, infos, outside, perfect = {}, {}, {}, {}, {}, {}
    for d in dates:
        x[d] = viirs(d, a.norm)
        t[d], cells[d], _, infos[d], outside[d], perfect[d], _ = targets(
            d, a.max_unsure, log, a.done_from, a.train_on)
    # blind dates: own checked (done) cells + every covered cell vs its reference map
    xe, te_t, e_chk, e_all, e_ch = {}, {}, {}, {}, {}
    for d in a.eval_dates:
        log(f"  BLIND {d}:")
        xe[d] = viirs(d, a.norm)
        te_t[d], e_chk[d], _, info_e, _, _, e_all[d] = targets(d, a.max_unsure, log)
        e_ch[d] = (te_t[d][0] + te_t[d][1]) > 0
        infos[f"blind {d}"] = {k: info_e[k] for k in ("targets", "done_polygons", "checked_cells")}
    wf_static, _ = static_layer()
    has_imperfect = any((cells[d] & ~perfect[d]).any() for d in dates)
    fp = fingerprint(a, {d: infos[d] for d in dates})
    if a.eval_dates:
        fp["blind"] = {d: infos[f"blind {d}"] for d in a.eval_dates}
    fpath = os.path.join(exp_dir, "data.json")
    if os.path.exists(fpath):
        old = json.load(open(fpath))
        diff = {k: (old.get(k), v) for k, v in fp.items() if old.get(k) != v}
        if diff:
            raise SystemExit(f"ERROR: {a.exp} was built on different data: {diff}\n"
                             f"       start a new experiment number instead.")
    else:
        json.dump({**fp, "note": a.note}, open(fpath, "w"), indent=1)

    channel = {d: (t[d][0] + t[d][1]) > 0 for d in dates}
    names = [f"f_{c}" for c in CLASS_NAMES] + ["f_channel"]
    for d in dates:
        tp = os.path.join(exp_dir, f"target_{d}.tif")
        if not os.path.exists(tp):
            write_tif(tp, list(t[d]) + [t[d][0] + t[d][1], cells[d].astype(np.float32),
                                        perfect[d].astype(np.float32)],
                      names + ["checked", "perfect"])
    X = torch.from_numpy(np.stack([x[d] for d in dates]))
    T = torch.from_numpy(np.stack([t[d] for d in dates]))

    from sklearn.ensemble import RandomForestRegressor
    for seed in a.seeds:
        sp = shared_split(cells, t, dates, a.split_from, a.block, seed)
        tr = {d: sp[d][0] for d in dates}
        te = {d: sp[d][1] for d in dates}
        log(f"\n-- seed {seed}: " + "; ".join(
            f"{d} train {int(tr[d].sum())} ({int((tr[d] & channel[d]).sum())} river/ice), "
            f"test {int(te[d].sum())} ({int((te[d] & channel[d]).sum())} river/ice)" for d in dates))

        def result(pred, pred_e=None):
            p_te, by_te = score_all(pred, t, te, channel, dates)
            p_tr, _ = score_all(pred, t, tr, channel, dates)
            p_out, by_out = score_all(pred, t, outside, channel, dates)
            r = {"test": p_te, "train": p_tr, "test_by_date": by_te,
                 "outside": p_out, "outside_by_date": by_out}
            if has_imperfect:                    # test cells in perfect done polygons only
                r["test_perfect"], _ = score_all(pred, t, {d: te[d] & perfect[d] for d in dates},
                                                 channel, dates)
            if pred_e:                           # blind dates
                r["eval"] = {d: {"checked": score(pred_e[d], te_t[d], e_chk[d], e_ch[d]),
                                 "all": score(pred_e[d], te_t[d], e_all[d], e_ch[d])}
                             for d in a.eval_dates}
            return r

        def static_pred(shape):
            # the static water layer as a "model": channel = static water fraction.
            # Only the channel MAE is meaningful (no ice/snow split).
            return np.stack([wf_static, np.zeros_like(wf_static), np.zeros_like(wf_static),
                             1 - wf_static]).astype(np.float32)

        bdir = os.path.join(exp_dir, "baselines", f"seed{seed}")     # once per seed
        if not os.path.exists(os.path.join(bdir, "metrics.json")):
            os.makedirs(bdir, exist_ok=True)
            Xtr = np.concatenate([x[d][:, tr[d]].T for d in dates])
            Ytr = np.concatenate([t[d][:, tr[d]].T for d in dates])
            mean_t = Ytr.mean(0)
            rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                                       random_state=seed, n_jobs=-1)
            rf.fit(Xtr, Ytr)
            pred_mean, pred_rf, pred_st = {}, {}, {}
            for d in dates:
                pred_mean[d] = np.broadcast_to(mean_t[:, None, None], t[d].shape).copy()
                pr = rf.predict(x[d].reshape(5, -1).T).T.reshape(t[d].shape)
                pred_rf[d] = pr / np.maximum(pr.sum(0, keepdims=True), 1e-9)
                pred_st[d] = static_pred(t[d].shape)
            em, er, es = {}, {}, {}
            for d in a.eval_dates:
                em[d] = np.broadcast_to(mean_t[:, None, None], te_t[d].shape).copy()
                pr = rf.predict(xe[d].reshape(5, -1).T).T.reshape(te_t[d].shape)
                er[d] = pr / np.maximum(pr.sum(0, keepdims=True), 1e-9)
                es[d] = static_pred(te_t[d].shape)
                write_tif(os.path.join(bdir, f"pred_rf_{d}.tif"), list(er[d]) + [er[d][0] + er[d][1]],
                          names)
            res = {"mean": result(pred_mean, em), "rf": result(pred_rf, er)}
            if a.eval_dates:
                res["static"] = result(pred_st, es)
            for nm in res:
                show(log, nm, res[nm]["test"])
                show_outside(log, nm, res[nm]["outside"])
                if len(dates) > 1:
                    show_dates(log, nm, res[nm]["test_by_date"])
                if a.eval_dates:
                    show_eval(log, nm, res[nm]["eval"])
            for d in dates:
                write_tif(os.path.join(bdir, f"pred_rf_{d}.tif"),
                          list(pred_rf[d]) + [pred_rf[d][0] + pred_rf[d][1]], names)
                write_tif(os.path.join(bdir, f"split_{d}.tif"),
                          [tr[d].astype(np.uint8) + 2 * te[d].astype(np.uint8)], ["split"],
                          dtype="uint8")
            json.dump(res, open(os.path.join(bdir, "metrics.json"), "w"), indent=1)

        M = torch.from_numpy(np.stack([tr[d] for d in dates]).astype(np.float32))[:, None]
        for arch in a.arch:
            run = os.path.join(exp_dir, arch, f"seed{seed}")
            if os.path.exists(os.path.join(run, "metrics.json")) and not a.overwrite:
                log(f"  {arch} seed {seed}: already done, skipped (--overwrite to redo)")
                continue
            os.makedirs(run, exist_ok=True)
            net, pred = train_one(torch, arch, X, T, M, a, seed, log)
            pred = {d: pred[i] for i, d in enumerate(dates)}
            pred_e = {}
            for d in a.eval_dates:
                with torch.no_grad():
                    pred_e[d] = torch.softmax(net(torch.from_numpy(xe[d])[None]), 1)[0].numpy()
                pp = os.path.join(run, f"pred_{d}.tif")
                write_tif(pp, list(pred_e[d]) + [pred_e[d][0] + pred_e[d][1]], names)
                open(pp[:-4] + ".qml", "w", encoding="utf-8").write(PRED_QML)
            res = {arch: result(pred, pred_e)}
            show(log, arch, res[arch]["test"])
            show_outside(log, arch, res[arch]["outside"])
            if len(dates) > 1:
                show_dates(log, arch, res[arch]["test_by_date"])
            if a.eval_dates:
                show_eval(log, arch, res[arch]["eval"])
            log(f"    (train channel MAE {res[arch]['train']['mae_channel']:.3f}, overfitting check)")
            torch.save(net.state_dict(), os.path.join(run, "model.pt"))
            for d in dates:
                pp = os.path.join(run, f"pred_{d}.tif")
                write_tif(pp, list(pred[d]) + [pred[d][0] + pred[d][1]], names)
                open(pp[:-4] + ".qml", "w", encoding="utf-8").write(PRED_QML)
                spp = os.path.join(run, f"split_{d}.tif")
                write_tif(spp, [tr[d].astype(np.uint8) + 2 * te[d].astype(np.uint8)], ["split"],
                          dtype="uint8")
                open(spp[:-4] + ".qml", "w", encoding="utf-8").write(SPLIT_QML)
            for d in a.predict_dates:
                if d in dates or d in a.eval_dates:
                    continue
                try:
                    with torch.no_grad():
                        p = torch.softmax(net(torch.from_numpy(viirs(d, a.norm))[None]), 1)[0].numpy()
                except Exception as e:                   # missing patch etc.
                    log(f"    could not predict {d}: {e}")
                    continue
                op = os.path.join(run, f"pred_{d}.tif")
                write_tif(op, list(p) + [p[0] + p[1]], names)
                open(op[:-4] + ".qml", "w", encoding="utf-8").write(PRED_QML)
            json.dump({**vars(a), "seed": seed, "arch": arch},
                      open(os.path.join(run, "config.json"), "w"), indent=1)
            json.dump(res, open(os.path.join(run, "metrics.json"), "w"), indent=1)

    rows = summarise(exp_dir)
    update_index()
    log("\n  TEST channel MAE, mean +- sd over seeds (lower is better):")
    for r in rows:
        per = "".join(f"   {d}: {r[f'{d}_mae_channel_mean']:.3f}" for d in dates
                      if r.get(f"{d}_mae_channel_mean", "") != "") if len(dates) > 1 else ""
        log(f"    {r['model']:7s} {r['mae_channel_mean']:.3f} +- {r['mae_channel_sd']:.3f}"
            f"  (n={r['seeds']}){per}")
    if any(r.get("outside_mae_channel_mean", "") != "" for r in rows):
        log("\n  OUTSIDE the done areas (not checked; vs unchecked RF-based reference) -- a model"
            "\n  that only works where it was trained shows up HERE:")
        for r in rows:
            if r.get("outside_mae_channel_mean", "") != "":
                log(f"    {r['model']:7s} channel MAE {r['outside_mae_channel_mean']:.3f}, false "
                    f"channel on land {r['outside_false_channel_on_land_cells_mean']:.3f}")
    for d in a.eval_dates:
        log(f"\n  BLIND {d} (never trained on), channel MAE mean over seeds:"
            f"\n    model    checked cells   on river cells   false ch. on land | all cells vs map")
        f = lambda r, k: ("   -  " if r.get(k, "") == "" else f"{r[k]:.3f}")
        for r in rows:
            log(f"    {r['model']:7s}  {f(r, f'blind_{d}_checked_mae_channel_mean'):>10}"
                f"   {f(r, f'blind_{d}_checked_mae_channel_on_channel_cells_mean'):>12}"
                f"   {f(r, f'blind_{d}_checked_false_channel_on_land_cells_mean'):>14}"
                f"    | {f(r, f'blind_{d}_all_mae_channel_mean')}")
    if has_imperfect:
        log("\n  TEST on perfect done polygons only (class_id != 1) vs all test cells:")
        for r in rows:
            log(f"    {r['model']:7s} perfect {r.get('test_perfect_mae_channel_mean', float('nan')):.3f} "
                f"(n~{r.get('test_perfect_n_cells_mean', 0):.0f})  vs all {r['mae_channel_mean']:.3f}")
    log(f"\n  saved in {os.path.relpath(exp_dir, NR_ROOT)}; runs/INDEX.csv updated")


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    from models import ARCHS
    p = argparse.ArgumentParser(description="VIIRS fraction models (U-Net / U-Net++ / plain CNN), "
                                            "organised by experiment.")
    p.add_argument("--exp", required=True, help="experiment folder, e.g. exp01_oct")
    p.add_argument("--rescore-outside", action="store_true",
                   help="only add the outside-the-done-areas score to an existing experiment "
                        "from its saved predictions (no training)")
    p.add_argument("--arch", nargs="+", default=list(ARCHS), choices=ARCHS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--date", nargs="+", default=["2023-10-04"],
                   help="one or more dates trained together")
    p.add_argument("--done-from", default=None,
                   help="use this date's done polygons for every date (read-only)")
    p.add_argument("--split-from", default=None,
                   help="date whose cells define the test blocks (default: first --date)")
    p.add_argument("--note", default="", help="one line for INDEX.csv (first call only)")
    p.add_argument("--epochs", type=int, default=1500)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--block", type=int, default=4)
    p.add_argument("--max-unsure", type=float, default=0.15)
    p.add_argument("--predict-dates", nargs="*", default=["2023-04-19", "2024-04-21"])
    p.add_argument("--norm", default="zscore", choices=["zscore", "anchor"],
                   help="VIIRS normalisation per image: zscore (exp00-03) or anchor "
                        "(median/MAD of stable land from the static water layer)")
    p.add_argument("--train-on", default="checked", choices=["checked", "all"],
                   help="checked = done cells only; all = every covered cell (noisy maps)")
    p.add_argument("--export-suffix", default=None, choices=["g08", "g06"],
                   help="which noisy-map variant to train on (RF gate 0.8 / 0.6)")
    p.add_argument("--eval-dates", nargs="*", default=[],
                   help="BLIND dates: never trained on, scored on their own done cells")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    EXPORT_SUFFIX = args.export_suffix
    if args.rescore_outside:
        rescore_outside(args.exp)
    else:
        main(args)
