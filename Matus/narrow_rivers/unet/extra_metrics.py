"""
Accuracy-style metrics for the saved predictions, next to the MAE we report.

Fraction quality (channel = river + ice fraction per cell):
  rmse, bias (mean predicted - reference; < 0 = under-predicts), r (Pearson), r2 (1 - SSE/SST)
Detection (a cell "has channel" when its fraction >= --thr, default 0.1):
  accuracy, balanced accuracy, precision, recall, F1, IoU
  -> accuracy is inflated by the many land cells; read balanced accuracy, F1, IoU.

Scenarios (mean over the 5 seeds; baselines from the same runs):
  oct_checked   blind October, 3,227 hand-checked cells   (exp04, exp05; exp03 on its own
                test cells only, since it trained on October)
  oct_outside   the 6,693 October cells outside the checked areas (exp03 vs exp05)
  apr19_all     2023-04-19, every covered cell vs its uncorrected draft map

Read only; writes runs/extra_metrics.csv.
Run from Matus/:  .venv\\Scripts\\python.exe narrow_rivers\\unet\\extra_metrics.py
"""

import os, sys, glob, json, csv, argparse
import numpy as np
import rasterio

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_unet as U

RUNS = os.path.join(HERE, "runs")


def metrics(p, t, thr):
    """p, t: 1-D channel fractions over the scored cells."""
    e = p - t
    sst = ((t - t.mean()) ** 2).sum()
    out = {"n": int(t.size), "mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())),
           "bias": float(e.mean()), "r2": float(1 - (e ** 2).sum() / sst) if sst > 0 else np.nan,
           "r": float(np.corrcoef(p, t)[0, 1]) if p.std() > 0 and t.std() > 0 else np.nan}
    P, T = p >= thr, t >= thr
    tp, fp, fn, tn = (P & T).sum(), (P & ~T).sum(), (~P & T).sum(), (~P & ~T).sum()
    rec = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1); prec = tp / max(tp + fp, 1)
    out.update({"accuracy": float((tp + tn) / t.size), "balanced_acc": float((rec + spec) / 2),
                "precision": float(prec), "recall": float(rec),
                "f1": float(2 * prec * rec / max(prec + rec, 1e-9)), "iou": float(tp / max(tp + fp + fn, 1)),
                "n_channel": int(T.sum())})
    return out


def chan(a):
    return a[0] + a[1]


def preds(exp, model, date):
    if model in ("rf",):
        fs = sorted(glob.glob(os.path.join(RUNS, exp, "baselines", "seed*", f"pred_rf_{date}.tif")))
    else:
        fs = sorted(glob.glob(os.path.join(RUNS, exp, model, "seed*", f"pred_{date}.tif")))
    return [(os.path.basename(os.path.dirname(f)), rasterio.open(f).read()[:4]) for f in fs]


def mean_of(ms):
    return {k: float(np.nanmean([m[k] for m in ms])) for k in ms[0]}


def main(thr):
    rows = []
    wf, _ = U.static_layer()
    static = np.stack([wf, 0 * wf, 0 * wf, 1 - wf])

    # --- October: reference + checked / outside masks (exp03's target file) -------------
    d = "2023-10-04"
    tb = rasterio.open(os.path.join(RUNS, "exp03_oct_spread", f"target_{d}.tif")).read()
    t_oct, chk = tb[:4], tb[5] > 0
    data = json.load(open(os.path.join(RUNS, "exp03_oct_spread", "data.json")))
    out_m = U.outside_mask(U.read_export(os.path.join(U.NR_ROOT, data["targets"])), chk, 0.15)
    tc = chan(t_oct)

    def add(scen, exp, model, note, ms):
        rows.append({"scenario": scen, "exp": exp, "model": model, "note": note, **mean_of(ms)})

    for exp in ("exp04_noisy_g08", "exp05_noisy_g06"):
        for model in ("rf", "unet", "unetpp", "cnn"):
            ms = [metrics(chan(p)[chk], tc[chk], thr) for _, p in preds(exp, model, d)]
            add("oct_checked", exp, model, "blind", ms)
        # naive mean = training-mean fractions (constant) -> from summary isn't per-cell; skip detection
    add("oct_checked", "-", "static", "static layer (partly circular)", [metrics(chan(static)[chk], tc[chk], thr)])
    for model in ("rf", "unet", "unetpp", "cnn"):          # exp03: own test cells only (in-sample date)
        ms = []
        for sd, p in preds("exp03_oct_spread", model, d):
            sp = rasterio.open(os.path.join(RUNS, "exp03_oct_spread", "baselines", sd, f"split_{d}.tif")).read(1) == 2
            ms.append(metrics(chan(p)[sp], tc[sp], thr))
        add("oct_checked", "exp03_oct_spread", model, "TRAINED on October, own test blocks only", ms)

    for exp in ("exp03_oct_spread", "exp05_noisy_g06"):
        for model in ("rf", "unet", "unetpp", "cnn"):
            ms = [metrics(chan(p)[out_m], tc[out_m], thr) for _, p in preds(exp, model, d)]
            add("oct_outside", exp, model, "outside checked areas", ms)

    # --- 2023-04-19 vs draft map ---------------------------------------------------------
    d = "2023-04-19"
    U.EXPORT_SUFFIX = None
    t, _, _, _, _, _, allc = U.targets(d, 0.15, lambda *a: None)
    tc = chan(t)
    for exp in ("exp03_oct_spread", "exp04_noisy_g08", "exp05_noisy_g06"):
        for model in ("rf", "unet", "unetpp", "cnn"):
            ps = preds(exp, model, d)
            if ps:
                add("apr19_all", exp, model, "vs uncorrected draft map", [metrics(chan(p)[allc], tc[allc], thr) for _, p in ps])
    add("apr19_all", "-", "static", "static layer", [metrics(chan(static)[allc], tc[allc], thr)])

    keys = list(rows[0])
    with open(os.path.join(RUNS, "extra_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    cols = ["mae", "rmse", "bias", "r", "r2", "accuracy", "balanced_acc", "precision", "recall", "f1", "iou"]
    for scen in ("oct_checked", "oct_outside", "apr19_all"):
        print(f"\n== {scen}  (detection threshold: channel fraction >= {thr})")
        print(f"  {'exp':18} {'model':7} " + " ".join(f"{c[:8]:>8}" for c in cols) + "   n / n_channel")
        for r in rows:
            if r["scenario"] == scen:
                print(f"  {r['exp'][:18]:18} {r['model']:7} " + " ".join(f"{r[c]:8.3f}" for c in cols)
                      + f"   {r['n']:.0f} / {r['n_channel']:.0f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--thr", type=float, default=0.1)
    main(p.parse_args().thr)
