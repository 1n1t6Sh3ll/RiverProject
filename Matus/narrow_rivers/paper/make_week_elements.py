"""
Presentation elements for the week 2026-11-17 -> 11-24 (one PNG per idea, white
background, for the deck). Numbers come from the experiment summaries; maps from
the saved predictions and reference exports. Read only, except the output folder.

  01_outside_failure.png      exp03: test vs outside the checked areas
  02_outside_vs_distance.png  exp03: outside error by distance to nearest checked cell
  03_training_dates.png       the 9 dates: 7 noisy training maps + 2 blind dates
  04_blind_scores.png         blind October (checked cells) + blind 2023-04-19 (draft map)
  05_blind_april_maps.png     2023-04-19: Landsat SWIR, draft map, exp03 CNN, exp05 U-Net
  06_static_layer.png         static 375 m water fraction: JRC only vs iter03 (+ added)
  ELEMENTS_notes.txt          what each element shows, with the numbers

Run from Matus/:
    .venv\\Scripts\\python.exe narrow_rivers\\paper\\make_week_elements.py --out "<folder>"
"""

import os, sys, glob, csv, json, argparse, math
import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LinearSegmentedColormap, BoundaryNorm

HERE = os.path.dirname(os.path.abspath(__file__))
NR = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(NR, "unet")); sys.path.insert(0, os.path.join(NR, "patches"))
sys.path.insert(0, os.path.join(NR, "classify"))
import patch_config as C
RUNS = os.path.join(NR, "unet", "runs")
REF = os.path.join(NR, "reference_masks")

# style: white surface, slate ink, reference categorical slots (validated) for series
INK, INK2, GRID = "#1e293b", "#64748b", "#e2e8f0"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"          # blue, orange, aqua (slots 1-3)
GOLD = "#c9a227"
plt.rcParams.update({"font.family": "Calibri", "font.size": 12, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": GRID, "figure.facecolor": "white",
                     "axes.facecolor": "white", "savefig.dpi": 200})
CH = LinearSegmentedColormap.from_list("ch", ["#ffffff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"])
LAT = 64.31
ASPECT = 1 / math.cos(math.radians(LAT))   # degree grid -> square metres on screen


def summary(exp):
    return {r["model"]: r for r in csv.DictReader(open(os.path.join(RUNS, exp, "summary.csv")))}


def tidy(ax, ylabel):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_ylabel(ylabel, color=INK2); ax.tick_params(length=0)


def bars(ax, cats, series, colours, labels, fmt="{:.3f}", label_top=True):
    n = len(series); w = 0.8 / n
    for k, (vals, col, lab) in enumerate(zip(series, colours, labels)):
        x = np.arange(len(cats)) + (k - (n - 1) / 2) * w
        b = ax.bar(x, vals, w - 0.03, color=col, label=lab, zorder=2)
        if label_top:
            for xi, v in zip(x, vals):
                if np.isfinite(v):
                    ax.text(xi, v + 0.005, fmt.format(v), ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_xticks(np.arange(len(cats))); ax.set_xticklabels(cats, color=INK)


NAMES = {"mean": "Naive guess", "rf": "Per-cell RF\n(VIIRS)", "unet": "U-Net", "unetpp": "U-Net++",
         "cnn": "Plain CNN", "static": "Static layer"}


def e01(out):
    s = summary("exp03_oct_spread")
    models = ["mean", "rf", "unet", "unetpp", "cnn"]
    te = [float(s[m]["mae_channel_mean"]) for m in models]
    ou = [float(s[m]["outside_mae_channel_mean"]) for m in models]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars(ax, [NAMES[m] for m in models], [te, ou], [S1, S2],
         ["Test cells (inside checked areas)", "Outside the checked areas"])
    tidy(ax, "Channel-fraction error (MAE)")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("October only (exp03): deep models look best on the test, worst outside",
                 loc="left", fontsize=15, color=INK, pad=12)
    fig.tight_layout(); fig.savefig(os.path.join(out, "01_outside_failure.png")); plt.close(fig)
    return dict(zip(models, zip(te, ou)))


def e02(out):
    # outside error by distance to the nearest checked cell (exp03, computed 2026-11-22
    # from the saved predictions; experiment log)
    bins = ["1-3 cells", "4-10 cells", "> 10 cells"]
    vals = {"U-Net": [0.18, 0.46, 0.47], "Plain CNN": [0.05, 0.14, 0.20], "Per-cell RF (VIIRS)": [0.03, 0.03, 0.04]}
    fig, ax = plt.subplots(figsize=(9, 5))
    bars(ax, bins, list(vals.values()), [S1, S2, S3], list(vals.keys()))
    tidy(ax, "Channel-fraction error (MAE), outside")
    ax.set_xlabel("Distance to the nearest hand-checked cell (1 cell = 375 m)", color=INK2)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("The further from checked data, the worse the deep models", loc="left",
                 fontsize=15, color=INK, pad=12)
    fig.tight_layout(); fig.savefig(os.path.join(out, "02_outside_vs_distance.png")); plt.close(fig)


def newest(date, pattern):
    fs = glob.glob(os.path.join(REF, date, "final", pattern))
    return max(fs, key=os.path.getmtime)


def class_map(path):
    with rasterio.open(path) as s:
        return s.read(1)


CLS_CMAP = ListedColormap(["#ffffff", C.CLASS_COLOURS[1], "#d946ef", "#a5f3fc", "#e7e5e4", "#94a3b8"])
CLS_NORM = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 9.5], CLS_CMAP.N)


def e03(out):
    dates = [("2024-06-22", "summer", "hand-checked", "*_final_2026-11-20.tif"),
             ("2023-07-24", "summer", "noisy", "*_final_*_g06.tif"),
             ("2026-08-01", "summer", "noisy", "*_final_*_g06.tif"),
             ("2024-09-02", "late summer", "noisy", "*_final_*_g06.tif"),
             ("2026-03-26", "winter snow", "noisy", "*_final_*_g06.tif"),
             ("2024-04-21", "breakup", "prof. labels + noisy", "*_final_*_g06.tif"),
             ("2023-05-05", "melt", "noisy", "*_final_*_g06.tif"),
             ("2023-04-19", "spring snow", "BLIND", "*_final_2026-11-24.tif"),
             ("2023-10-04", "freeze-up", "BLIND", "*_final_2026-11-22.tif")]
    fig, axs = plt.subplots(1, len(dates), figsize=(16, 7.2))
    for ax, (d, season, role, pat) in zip(axs, dates):
        m = class_map(newest(d, pat))
        ax.imshow(m, cmap=CLS_CMAP, norm=CLS_NORM, interpolation="nearest", aspect=ASPECT)
        ax.set_xticks([]); ax.set_yticks([])
        blind = role == "BLIND"
        for sp in ax.spines.values():
            sp.set_color(GOLD if blind else GRID); sp.set_linewidth(3 if blind else 1)
        ax.set_title(f"{d}\n{season}", fontsize=11, color=INK)
        ax.set_xlabel(role, fontsize=11, color=GOLD if blind else INK2, fontweight="bold" if blind else None)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=C.CLASS_COLOURS[1], label="river / open water"),
                        Patch(color="#d946ef", label="river ice"), Patch(color="#a5f3fc", label="snow"),
                        Patch(color="#e7e5e4", label="land"), Patch(color="#94a3b8", label="unsure")],
               loc="lower center", ncol=5, frameon=False)
    fig.suptitle("7 training dates (uncorrected Landsat-RF maps, 60 % gate) + 2 blind dates never trained on",
                 x=0.01, ha="left", fontsize=15, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(os.path.join(out, "03_training_dates.png")); plt.close(fig)


def e04(out):
    s4, s5 = summary("exp04_noisy_g08"), summary("exp05_noisy_g06")
    models = ["mean", "rf", "unet", "unetpp", "cnn"]
    k = "blind_2023-10-04_checked_mae_channel_mean"
    oct4 = [float(s4[m][k]) for m in models]; oct5 = [float(s5[m][k]) for m in models]
    # 2023-04-19 vs its draft map (exp03 scored from its saved predictions, 2026-11-24)
    arch = ["unet", "unetpp", "cnn"]
    a3 = [0.229, 0.254, 0.156]
    ka = "blind_2023-04-19_all_mae_channel_mean"
    a4 = [float(s4[m][ka]) for m in arch]; a5 = [float(s5[m][ka]) for m in arch]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [5, 3.4]})
    bars(ax1, [NAMES[m] for m in models], [oct4, oct5], [S3, S1],
         ["exp04: 7 dates, 80 % maps", "exp05: 7 dates, 60 % maps"])
    tidy(ax1, "Channel-fraction error (MAE)")
    ax1.set_title("Blind October: 3,227 hand-checked cells", loc="left", fontsize=14, color=INK)
    ax1.legend(frameon=False, loc="upper left"); ax1.set_ylim(0, 0.1)
    bars(ax2, [NAMES[m] for m in arch], [a3, a4, a5], [S2, S3, S1],
         ["exp03: October only", "exp04", "exp05"])
    tidy(ax2, "")
    ax2.set_title("Blind 2023-04-19 vs its draft map", loc="left", fontsize=14, color=INK)
    ax2.legend(frameon=False, loc="upper right")
    fig.suptitle("Trained on 7 dates: no more false river on unseen dates (but on October, close to the naive guess)",
                 x=0.01, ha="left", fontsize=16, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(out, "04_blind_scores.png")); plt.close(fig)
    return models, oct4, oct5, a3, a4, a5


def mean_pred(exp, arch, date):
    ps = [rasterio.open(f).read(5) for f in sorted(glob.glob(os.path.join(RUNS, exp, arch, "seed*", f"pred_{date}.tif")))]
    return np.mean(ps, 0)


def e05(out):
    d = "2023-04-19"
    with rasterio.open(os.path.join(NR, "patches", "nenana_20230419", f"{d}_swir.tif")) as s:
        swir = np.moveaxis(s.read(), 0, -1)
    with rasterio.open(newest(d, "*_fractions_375m_2026-11-24.tif")) as s:
        b = {s.descriptions[i]: s.read(i + 1) for i in range(s.count)}
    known = b["f_river"] + b["f_ice"] + b["f_snow"] + b["f_land"]
    ref = np.where(known > 0, (b["f_river"] + b["f_ice"]) / np.maximum(known, 1e-9), np.nan)
    panels = [("Landsat SWIR\n(snow/ice cyan, water black)", swir, None),
              ("Draft reference\n(Landsat RF, uncorrected)", ref, CH),
              ("exp03 CNN\n(October only)", mean_pred("exp03_oct_spread", "cnn", d), CH),
              ("exp05 U-Net\n(7 dates, 60 % maps)", mean_pred("exp05_noisy_g06", "unet", d), CH),
              ("exp05 CNN\n(7 dates, 60 % maps)", mean_pred("exp05_noisy_g06", "cnn", d), CH)]
    fig, axs = plt.subplots(1, 5, figsize=(15, 9))
    for ax, (t, img, cm) in zip(axs, panels):
        res = 0.00027027 if cm is None else 0.00337838          # Landsat / VIIRS cell, degrees
        ext = (0, img.shape[1] * res, 0, img.shape[0] * res)
        if cm is None:
            ax.imshow(img, aspect=ASPECT, extent=ext)
        else:
            im = ax.imshow(img, cmap=cm, vmin=0, vmax=1, interpolation="nearest", aspect=ASPECT, extent=ext)
        ax.set_xlim(0, 80 * 0.00337838); ax.set_ylim(0, 132 * 0.00337838)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(t, fontsize=12, color=INK)
        for sp in ax.spines.values():
            sp.set_color(GRID)
    cb = fig.colorbar(im, ax=list(axs), orientation="horizontal", fraction=0.035, pad=0.03, shrink=0.6)
    cb.set_label("Channel fraction (river + ice) per 375 m cell, mean of 5 seeds", color=INK2)
    cb.outline.set_visible(False)
    fig.suptitle("Blind date 2023-04-19: from 'river everywhere' to the channel", x=0.01, ha="left",
                 fontsize=16, color=INK)
    fig.savefig(os.path.join(out, "05_blind_april_maps.png"), bbox_inches="tight"); plt.close(fig)


def e06(out):
    wf = os.path.join(NR, "water_fraction", "iter03")
    jrc = rasterio.open(os.path.join(wf, "wf_375m_box_jrc.tif")).read(1)
    ours = rasterio.open(os.path.join(wf, "wf_375m_box_w1.tif")).read(1)
    jrc = np.where(jrc < -1, np.nan, jrc); ours = np.where(ours < -1, np.nan, ours)
    add = ours - jrc
    fig, axs = plt.subplots(1, 3, figsize=(10, 9))
    for ax, (t, img, vmax) in zip(axs, [("JRC occurrence only", jrc, 1), ("+ our mapped water (iter03)", ours, 1),
                                        ("Added by our water", add, 0.3)]):
        im = ax.imshow(img, cmap=CH, vmin=0, vmax=vmax, interpolation="nearest", aspect=ASPECT)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(t, fontsize=12, color=INK)
        c = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.04, pad=0.02)
        c.outline.set_visible(False)
    fig.suptitle("Static 375 m water fraction: 13.93 -> 16.97 km² in the box, 993 cells gained narrow channels",
                 x=0.01, ha="left", fontsize=14, color=INK)
    fig.savefig(os.path.join(out, "06_static_layer.png"), bbox_inches="tight"); plt.close(fig)


ICE = LinearSegmentedColormap.from_list("ice", ["#ffffff", "#f5d0fe", "#d946ef", "#a21caf", "#581c87"])
BAND = {"ice": 2, "channel": 5}


def ref_fraction(date, pattern, what):
    with rasterio.open(newest(date, pattern)) as s:
        b = {s.descriptions[i]: s.read(i + 1) for i in range(s.count)}
    known = b["f_river"] + b["f_ice"] + b["f_snow"] + b["f_land"]
    num = b["f_ice"] if what == "ice" else b["f_river"] + b["f_ice"]
    return np.where(known > 0, num / np.maximum(known, 1e-9), np.nan)


def mean_band(exp, arch, date, band):
    ps = [rasterio.open(f).read(band) for f in sorted(glob.glob(os.path.join(RUNS, exp, arch, "seed*", f"pred_{date}.tif")))]
    return np.mean(ps, 0)


def map_row(out, fname, title, date, ref_pattern, preds, what, cbar):
    """Landsat SWIR | reference | one panel per (label, exp, arch). Same extent, degree grid."""
    patch = os.path.join(NR, "patches", f"nenana_{date.replace('-', '')}")
    with rasterio.open(os.path.join(patch, f"{date}_swir.tif")) as s:
        swir = np.moveaxis(s.read(), 0, -1)
    cm = ICE if what == "ice" else CH
    panels = [("Landsat SWIR\n(snow/ice cyan, water black)", swir, None),
              (f"Reference\n{ref_pattern[1]}", ref_fraction(date, ref_pattern[0], what), cm)]
    panels += [(lab, mean_band(exp, arch, date, BAND[what]), cm) for lab, exp, arch in preds]
    fig, axs = plt.subplots(1, len(panels), figsize=(3 * len(panels), 9))
    for ax, (t, img, c) in zip(axs, panels):
        res = 0.00027027 if c is None else 0.00337838
        ext = (0, img.shape[1] * res, 0, img.shape[0] * res)
        if c is None:
            ax.imshow(img, aspect=ASPECT, extent=ext)
        else:
            im = ax.imshow(img, cmap=c, vmin=0, vmax=1, interpolation="nearest", aspect=ASPECT, extent=ext)
        ax.set_xlim(0, 80 * 0.00337838); ax.set_ylim(0, 132 * 0.00337838)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(t, fontsize=12, color=INK)
        for sp in ax.spines.values():
            sp.set_color(GRID)
    cb = fig.colorbar(im, ax=list(axs), orientation="horizontal", fraction=0.035, pad=0.03, shrink=0.6)
    cb.set_label(cbar, color=INK2); cb.outline.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=16, color=INK)
    fig.savefig(os.path.join(out, fname), bbox_inches="tight"); plt.close(fig)


def e07(out):
    map_row(out, "07_blind_april_ice.png", "Blind date 2023-04-19: river-ice fraction",
            "2023-04-19", ("*_fractions_375m_2026-11-24.tif", "(Landsat RF draft, uncorrected)"),
            [("exp03 CNN\n(October only)", "exp03_oct_spread", "cnn"),
             ("exp05 U-Net\n(7 dates, never saw this date)", "exp05_noisy_g06", "unet"),
             ("exp05 CNN\n(7 dates, never saw this date)", "exp05_noisy_g06", "cnn")],
            "ice", "River-ice fraction per 375 m cell, mean of 5 seeds")


def e08(out):
    map_row(out, "08_october_ice.png", "October 2023-10-04 (freeze-up): river-ice fraction",
            "2023-10-04", ("*_fractions_375m_2026-11-22.tif", "(your checked final map)"),
            [("exp03 U-Net\n(TRAINED on October)", "exp03_oct_spread", "unet"),
             ("exp05 U-Net\n(never saw October)", "exp05_noisy_g06", "unet"),
             ("exp05 CNN\n(never saw October)", "exp05_noisy_g06", "cnn")],
            "ice", "River-ice fraction per 375 m cell, mean of 5 seeds")


def e09(out):
    r = json.load(open(os.path.join(HERE, "_improvement_numbers.json")))
    arch = ["unet", "unetpp", "cnn"]
    e3 = [r[f"exp03_oct_spread/{a}"][0] for a in arch]
    e5 = [r[f"exp05_noisy_g06/{a}"][0] for a in arch]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1, 1]})
    bars(ax1, [NAMES[a] for a in arch], [e3, e5], [S2, S1],
         ["exp03: October only (TRAINED on October)", "exp05: 7 other dates (NEVER saw October)"])
    tidy(ax1, "Channel-fraction error (MAE)"); ax1.legend(frameon=False, loc="upper right")
    ax1.set_ylim(0, 0.45)
    ax1.set_title("Same 6,693 October cells outside your checked areas", loc="left", fontsize=14, color=INK)
    bins = ["1-3 cells", "4-10 cells", "> 10 cells"]
    bars(ax2, bins, [r["exp03_oct_spread/unet"][2], r["exp05_noisy_g06/unet"][2]], [S2, S1],
         ["exp03 U-Net", "exp05 U-Net"])
    tidy(ax2, ""); ax2.legend(frameon=False, loc="upper left"); ax2.set_ylim(0, 0.55)
    ax2.set_xlabel("Distance to the nearest hand-checked cell (1 cell = 375 m)", color=INK2)
    ax2.set_title("U-Net error by distance: the growth is gone", loc="left", fontsize=14, color=INK)
    fig.suptitle("The collapse is fixed: 10x lower error outside the checked areas, on a date never trained on",
                 x=0.01, ha="left", fontsize=16, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(out, "09_improvement.png")); plt.close(fig)
    return r


def e10(out):
    """2024-04-21: river + ice (10) and ice only (11) as two separate elements."""
    ref = ("*_fractions_375m_*_g06.tif", "(professor's labels + RF)")
    preds = [("exp03 U-Net\n(October only, blind)", "exp03_oct_spread", "unet"),
             ("exp05 U-Net\n(training date)", "exp05_noisy_g06", "unet"),
             ("exp05 CNN\n(training date)", "exp05_noisy_g06", "cnn")]
    map_row(out, "10_breakup_2024-04-21.png",
            "2024-04-21 breakup (professor's labels): river + ice fraction",
            "2024-04-21", ref, preds, "channel", "River + ice fraction per 375 m cell, mean of 5 seeds")
    map_row(out, "11_breakup_2024-04-21_ice.png",
            "2024-04-21 breakup (professor's labels): ice-only fraction",
            "2024-04-21", ref, preds, "ice", "Ice-only fraction per 375 m cell, mean of 5 seeds")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    r1 = e01(a.out); e02(a.out); e03(a.out)
    models, oct4, oct5, a3, a4, a5 = e04(a.out); e05(a.out); e06(a.out)
    e07(a.out); e08(a.out); r9 = e09(a.out); e10(a.out)
    with open(os.path.join(a.out, "ELEMENTS_notes.txt"), "w", encoding="utf-8") as f:
        f.write("Elements, week 2026-11-17 -> 11-24 (make_week_elements.py). Lower MAE = better.\n\n")
        f.write("01 exp03 (October only, 3,227 checked cells spread over the box): test vs OUTSIDE MAE\n")
        for m, (t, o) in r1.items():
            f.write(f"   {NAMES[m].replace(chr(10), ' '):22} test {t:.3f}   outside {o:.3f}\n")
        f.write("02 outside error vs distance to nearest checked cell: U-Net .18/.46/.47, CNN .05/.14/.20, "
                "RF .03/.03/.04 (1-3 / 4-10 / >10 cells)\n")
        f.write("03 dates: 7 training maps (uncorrected all-season Landsat RF, gate 0.6; June = hand-checked final)\n"
                "   + 2 blind dates (gold frame). Snow-covered dates use raw RF features, others anchored.\n")
        f.write("04 blind October checked cells (exp04 80 % maps / exp05 60 % maps):\n")
        for m, x, y in zip(models, oct4, oct5):
            f.write(f"   {NAMES[m].replace(chr(10), ' '):22} {x:.3f} / {y:.3f}\n")
        f.write("   static layer as prediction 0.016 (partly circular: frozen-date maps take their channel from June)\n")
        f.write("   blind 2023-04-19 vs uncorrected draft map, U-Net/U-Net++/CNN: exp03 "
                + "/".join(f"{v:.3f}" for v in a3) + ", exp04 " + "/".join(f"{v:.3f}" for v in a4)
                + ", exp05 " + "/".join(f"{v:.3f}" for v in a5) + "\n")
        f.write("   honest limit: on October river cells best model 0.156 vs naive 0.179 -- land right, amount weak\n")
        f.write("05 2023-04-19 maps, channel fraction, mean of 5 seeds\n")
        f.write("06 static layer iter03 (JRC + our June water, w=1, only where JRC=0): 13.93 -> 16.97 km2\n")
        f.write("07 2023-04-19 (blind) river-ice fraction: draft reference vs exp03 CNN, exp05 U-Net, exp05 CNN\n")
        f.write("08 October river-ice fraction: checked final vs exp03 U-Net (trained on Oct) vs exp05 (never saw Oct)\n")
        f.write("09 same 6,693 October cells outside the checked areas, channel MAE exp03 -> exp05:\n")
        for ar in ("unet", "unetpp", "cnn"):
            x, y = r9[f"exp03_oct_spread/{ar}"], r9[f"exp05_noisy_g06/{ar}"]
            f.write(f"   {NAMES[ar]:10} {x[0]:.3f} -> {y[0]:.3f}   false channel on land {x[1]:.3f} -> {y[1]:.3f}"
                    f"   by distance 1-3/4-10/>10: {'/'.join(f'{v:.3f}' for v in x[2])} -> "
                    f"{'/'.join(f'{v:.3f}' for v in y[2])}\n")
        f.write("   exp03 trained ON October; exp05 never saw October at all.\n")
        f.write("10 2024-04-21 (professor's breakup date) channel fraction: exp03 blind vs exp05 (training date, "
                "so only a visual of the fit); false open-water patches on land copied from the RF\n")
        f.write("11 same date, ice-only fraction: clean, the ice follows the channel\n")
    print("wrote", a.out)
