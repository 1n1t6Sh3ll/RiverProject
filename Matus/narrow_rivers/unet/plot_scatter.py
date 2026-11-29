"""
Scatter plots: predicted vs reference channel fraction (river + ice) per VIIRS
cell, TEST cells only, pooled over all seeds of one experiment. One panel per
model (per-cell RF baseline + every arch that was run), same axes.

Each seed has its own held-out blocks, so pooling seeds gives every checked cell
up to several test predictions; each point is one (cell, seed) prediction.

Output: runs/<exp>/scatter_channel.png (+ scatter_<class>.png with --all-classes)

Run from Matus/:
    .venv\\Scripts\\python.exe narrow_rivers\\unet\\plot_scatter.py --exp exp01_oct
"""

import os, sys, json, argparse
import numpy as np
import rasterio

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
ARCH_DIRS = ("unet", "unetpp", "cnn")
LABEL = {"rf": "Per-cell RF (baseline)", "unet": "U-Net", "unetpp": "U-Net++", "cnn": "Plain 2D CNN"}
BANDS = {"channel": 5, "river": 1, "ice": 2, "snow": 3, "land": 4}


def read(path, band):
    with rasterio.open(path) as s:
        return s.read(band)


def collect(exp_dir, dates, band):
    """{model: (ref, pred, date_index, n_seeds)} over the test cells of every date."""
    refs = {d: read(os.path.join(exp_dir, f"target_{d}.tif"), band) for d in dates}
    out = {}
    groups = [("rf", os.path.join(exp_dir, "baselines"), "pred_rf_{}.tif")] + \
             [(a, os.path.join(exp_dir, a), "pred_{}.tif") for a in ARCH_DIRS]
    for name, gdir, fname in groups:
        if not os.path.isdir(gdir):
            continue
        r, p, di, seeds = [], [], [], set()
        for sd in sorted(os.listdir(gdir)):
            for i, d in enumerate(dates):
                pp = os.path.join(gdir, sd, fname.format(d))
                sp = os.path.join(gdir, sd, f"split_{d}.tif")
                if not (os.path.exists(pp) and os.path.exists(sp)):
                    continue
                te = read(sp, 1) == 2
                r.append(refs[d][te]); p.append(read(pp, band)[te])
                di.append(np.full(int(te.sum()), i)); seeds.add(sd)
        if r:
            out[name] = (np.concatenate(r), np.concatenate(p), np.concatenate(di), len(seeds))
    return out


COLOURS = ["#2171b5", "#e6550d", "#31a354"]


def plot(data, what, exp, path, dates):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(data)
    fig, ax = plt.subplots(1, n, figsize=(4.2 * n, 4.4), squeeze=False)
    for i, (name, (r, p, di, ns)) in enumerate(data.items()):
        a = ax[0, i]
        for j, d in enumerate(dates):
            sel = di == j
            a.scatter(r[sel], p[sel], s=9, alpha=0.35, color=COLOURS[j % 3], edgecolors="none",
                      label=f"{d} (MAE {np.abs(p[sel] - r[sel]).mean():.3f})" if len(dates) > 1 else None)
        if len(dates) > 1:
            a.legend(fontsize=7, loc="upper left", markerscale=2)
        a.plot([0, 1], [0, 1], color="#888", lw=1, ls="--")
        mae = np.abs(p - r).mean()
        rr = np.corrcoef(r, p)[0, 1] if r.std() > 0 and p.std() > 0 else float("nan")
        a.set_title(f"{LABEL.get(name, name)}\nMAE {mae:.3f}   r {rr:.2f}   "
                    f"({len(r)} pts, {ns} seeds)", fontsize=10)
        a.set_xlim(-0.02, 1.02); a.set_ylim(-0.02, 1.02); a.set_aspect("equal")
        a.set_xlabel(f"reference {what} fraction"); a.grid(alpha=0.25)
        if i == 0:
            a.set_ylabel(f"predicted {what} fraction")
    fig.suptitle(f"{exp}: predicted vs reference {what} fraction, test cells", fontsize=12, y=1.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(a):
    exp_dir = os.path.join(RUNS, a.exp)
    dj = json.load(open(os.path.join(exp_dir, "data.json")))
    dates = dj.get("dates") or [dj["date"]]
    for what in (["channel", "river", "ice", "snow", "land"] if a.all_classes else ["channel"]):
        data = collect(exp_dir, dates, BANDS[what])
        if not data:
            raise SystemExit(f"ERROR: no predictions in {exp_dir}")
        out = os.path.join(exp_dir, f"scatter_{what}.png")
        plot(data, what, a.exp, out, dates)
        print(f"  wrote {os.path.relpath(out, HERE)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Predicted vs reference fraction scatter plots.")
    p.add_argument("--exp", required=True)
    p.add_argument("--all-classes", action="store_true", help="also river, ice, snow, land")
    main(p.parse_args())
