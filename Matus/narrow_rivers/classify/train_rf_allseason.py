"""
One all-season Landsat Random Forest, trained on the hand labels of several dates
and applied to every Nenana date (plan of 2026-11-23: noisy reference maps for
multi-date VIIRS training).

This only makes ANSWER SHEETS (Landsat drafts) for the VIIRS models; the VIIRS
models never see Landsat. Unlike train_rf.py (one model per date), the dates are
pooled, so every feature is ANCHORED per date: minus its median over the date's
dry land (JRC occurrence == 0). Same rule as the cross-date experiments in
qc/experiments/transfer_anchored.py and CLAUDE.md (the shift between dates is
haze, not sun angle).

EXCEPTION, found 2026-11-23: fully snow-covered scenes (2023-04-19, 2023-05-05,
2026-03-26: dry-land NDSI median > 0.4). There "typical land" IS snow, so after
anchoring snow looks like ordinary land; the anchored model called ~20 % of the
box river, 0 % of it inside JRC. Snow is physically the same on every date, so
those dates use a second forest on RAW features (same labels): it puts 83-91 %
of the JRC>=50 channel into ice/snow, which the channel rule turns into ice.
Per date and label-free: dry-land NDSI median > SNOW_NDSI -> raw, else anchored.

Training dates and labels (read only):
  2024-06-22  our v3 labels   (river, land)
  2023-10-04  our labels      (river, ice, snow, land)
  2024-04-21  the professor's labels (user's decision 2026-11-23)
Each date gets the same total sample weight, so June's 56k pixels do not drown
the frozen dates. class_weight stays None (balanced inflates river area ~3x).

Summer dates (June-September) are predicted as river/land only: ice and snow
probabilities are dropped there, because there is no ice or snow in those
scenes (bright gravel would otherwise become "snow").
Confidence gate (default 0.8) on river / frozen (ice+snow) / land, as
train_rf.py --frozen-gate: ice vs snow is decided later by the channel rule.
Hand labels of the training dates win over the model. 2025-07-04 is never touched.

Check printed first: leave-one-date-out -- train on two dates, predict the third
date's labelled pixels (per-class recall).

Outputs: patches/nenana_<d>/rf_allseason/<d>_rf_class.tif (+ confidence, qml),
         classify/qc/rf_allseason_summary.json

Run from Matus/:
    .venv\\Scripts\\python.exe narrow_rivers\\classify\\train_rf_allseason.py
"""

import os, sys, csv, json, argparse
import numpy as np
import rasterio

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_rf as T
EX, C = T.EX, T.C

TRAIN_DATES = ["2024-06-22", "2023-10-04", "2024-04-21"]
PREDICT_DATES = ["2023-04-19", "2023-05-05", "2023-07-24", "2023-10-04", "2024-04-21",
                 "2024-06-22", "2024-09-02", "2026-03-26", "2026-08-01"]
HELD_OUT = "2025-07-04"            # never labelled, never trained on, never predicted here
OUT = "rf_allseason"
SNOW_NDSI = 0.4                    # dry-land NDSI median above this = snow-covered scene
assert HELD_OUT not in TRAIN_DATES + PREDICT_DATES

patch = lambda d: os.path.join(EX.PATCHES, f"nenana_{d.replace('-', '')}")
is_summer = lambda d: int(d[5:7]) in (6, 7, 8, 9)


def anchored_features(d):
    P = patch(d)
    with rasterio.open(f"{P}/{d}_sr.tif") as s:
        sr, prof = s.read().astype(np.float32), s.profile
    with rasterio.open(f"{P}/{d}_thermal.tif") as s:
        th = s.read(1).astype(np.float32)
    with rasterio.open(f"{P}/{d}_water_occurrence.tif") as s:
        occ = s.read(1)
    F = EX.features(sr, th)
    ok = np.isfinite(F).all(0)
    dry = ok & (occ == 0)
    med = np.array([np.median(F[i][dry]) for i in range(len(F))], np.float32)
    return F, F - med[:, None, None], ok, prof, med


def samples(d, F):
    rows = [r for r in csv.DictReader(open(os.path.join(HERE, f"samples_{d}.csv"), encoding="utf-8"))
            if int(r["class_id"]) in C.CLASSES]
    R = np.array([int(r["row"]) for r in rows]); Cc = np.array([int(r["col"]) for r in rows])
    X = F[:, R, Cc].T
    y = np.array([int(r["class_id"]) for r in rows])
    ok = np.isfinite(X).all(1)
    return X[ok], y[ok]


def forest(n, seed):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=n, min_samples_leaf=5, class_weight=None,
                                  n_jobs=-1, random_state=seed)


def fit(data, dates, n, seed):
    X = np.concatenate([data[d][0] for d in dates])
    y = np.concatenate([data[d][1] for d in dates])
    w = np.concatenate([np.full(len(data[d][1]), 1.0 / len(data[d][1])) for d in dates])
    return forest(n, seed).fit(X, y, sample_weight=w * len(y) / len(dates))


def proba_for(rf, X, d):
    p = rf.predict_proba(X)
    if is_summer(d):
        for c in (2, 3):
            if c in rf.classes_:
                p[:, list(rf.classes_).index(c)] = 0
        p /= np.maximum(p.sum(1, keepdims=True), 1e-9)
    return p


def main(a):
    names = dict(C.CLASSES)
    feats, mode = {}, {}
    print("anchoring medians (dry land, JRC=0) per date:")
    for d in sorted(set(TRAIN_DATES + PREDICT_DATES)):
        Fr, Fa, ok, prof, med = anchored_features(d)
        mode[d] = "raw" if med[EX.FEATURES.index("ndsi")] > SNOW_NDSI else "anchored"
        feats[d] = {"raw": Fr, "anchored": Fa, "ok": ok, "prof": prof}
        print(f"  {d}  " + " ".join(f"{f}={m:.3f}" for f, m in zip(EX.FEATURES, med))
              + f"  -> {mode[d]}")
    summ = {"train_dates": TRAIN_DATES, "snow_ndsi": SNOW_NDSI, "lodo": {}, "dates": {}}
    rfs = {}
    for m in ("anchored", "raw"):
        data = {d: samples(d, feats[d][m]) for d in TRAIN_DATES}
        if m == "anchored":
            for d in TRAIN_DATES:
                print(f"  labels {d}: " + ", ".join(f"{names[c]} {int((data[d][1] == c).sum()):,}"
                                                    for c in C.CLASSES if (data[d][1] == c).any()))
        print(f"\nLEAVE-ONE-DATE-OUT, {m} features (train on the other two dates, "
              f"predict this date's labels):")
        summ["lodo"][m] = {}
        for d in TRAIN_DATES:
            rf = fit(data, [o for o in TRAIN_DATES if o != d], a.n_estimators, a.seed)
            X, y = data[d]
            pred = rf.classes_[proba_for(rf, X, d).argmax(1)]
            # ice vs snow is decided by the channel rule later -> also report "frozen"
            rec = {names[c]: round(float((pred[y == c] == c).mean()), 3)
                   for c in C.CLASSES if (y == c).any()}
            fz = np.isin(y, (2, 3))
            if fz.any():
                rec["frozen (ice+snow)"] = round(float(np.isin(pred[fz], (2, 3)).mean()), 3)
            summ["lodo"][m][d] = rec
            print(f"  {d}: recall " + ", ".join(f"{k} {v:.3f}" for k, v in rec.items()))
        rfs[m] = fit(data, TRAIN_DATES, a.n_estimators, a.seed)
        print("  importances: " + ", ".join(f"{f} {v:.2f}" for f, v in sorted(
            zip(EX.FEATURES, rfs[m].feature_importances_), key=lambda t: -t[1])[:5]))

    print(f"\nPREDICT every date (gate {a.min_conf} on river / frozen / land):")
    for d in PREDICT_DATES:
        rf = rfs[mode[d]]
        ci = {c: i for i, c in enumerate(rf.classes_.tolist())}
        F, ok, prof = feats[d][mode[d]], feats[d]["ok"], feats[d]["prof"]
        H, W = ok.shape
        p = proba_for(rf, F[:, ok].T, d)
        cls = np.full((H, W), C.NODATA_CLASS, np.uint8)
        conf = np.zeros((H, W), np.float32)
        cls[ok] = rf.classes_[p.argmax(1)]
        grouped = np.stack([p[:, ci[1]], p[:, ci[2]] + p[:, ci[3]], p[:, ci[4]]], 1)
        conf[ok] = grouped.max(1)
        cls[ok & (conf < a.min_conf)] = C.NODATA_CLASS
        n_hand = 0
        if d in TRAIN_DATES:
            yr, _, _ = EX.label_rasters(os.path.join(patch(d), "labels", f"labels_{d}.shp"),
                                        (H, W), prof["transform"])
            hand = np.isin(yr, C.CLASSES)
            cls[hand] = yr[hand]; conf[hand] = 1.0
            n_hand = int(hand.sum())
        with rasterio.open(os.path.join(patch(d), f"{d}_water_occurrence.tif")) as s:
            occ = s.read(1)
        riv = cls == 1
        share = {names.get(c, "unsure"): round(100 * float((cls == c).mean()), 2)
                 for c in (*C.CLASSES, C.NODATA_CLASS)}
        jrc_in = float(((occ > 0) & (occ != 255))[riv].mean()) if riv.any() else float("nan")
        chan = (occ >= 50) & (occ != 255)
        chan_pct = {names[c]: round(100 * float((cls[chan] == c).mean()), 1) for c in (1, 2, 3)}
        summ["dates"][d] = {"features": mode[d], "share_pct": share,
                            "river_in_jrc_pct": round(100 * jrc_in, 1),
                            "jrc50_channel_pct": chan_pct,
                            "summer_mode": is_summer(d), "hand_px": n_hand}
        print(f"  {d} {mode[d]:8}{' summer' if is_summer(d) else '       '} " +
              " ".join(f"{k} {v:5.2f}%" for k, v in share.items()) +
              "  | JRC>=50 channel: " + " ".join(f"{k} {v:.0f}%" for k, v in chan_pct.items()))
        out = os.path.join(patch(d), a.out)
        os.makedirs(out, exist_ok=True)
        base = os.path.join(out, f"{d}_rf")
        T.write(base + "_class.tif", cls, prof, "uint8", C.NODATA_CLASS,
                f"rf class, all-season, {mode[d]} features (train " + " ".join(TRAIN_DATES) + ")")
        T.write(base + "_confidence.tif", conf, prof, "float32", 0.0, "max grouped probability")
        open(base + "_class.qml", "w", encoding="utf-8").write(T.class_qml(True))
        open(base + "_confidence.qml", "w", encoding="utf-8").write(T.conf_qml(a.min_conf))
    summ["min_conf"] = a.min_conf
    json.dump(summ, open(os.path.join(HERE, "qc", f"{a.out}_summary.json"), "w"), indent=1)
    print("\n  wrote patches/nenana_<date>/rf_allseason/ and qc/rf_allseason_summary.json;"
          " label shapefiles only read.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="All-season anchored Landsat RF -> answer-sheet drafts.")
    p.add_argument("--min-conf", type=float, default=0.8)
    p.add_argument("--n-estimators", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=OUT,
                   help="output folder inside each patch (default rf_allseason = gate 0.8; "
                        "rf_allseason_g06 = gate 0.6, 2026-11-24 comparison)")
    main(p.parse_args())
