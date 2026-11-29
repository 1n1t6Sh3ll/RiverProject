"""
Rebuild the noisy reference maps of the multi-date training (plan 2026-11-23) for ONE
RF-gate variant, in one go: make_base -> select_cells -> apply_overrides per date.

Variants (2026-11-24, both trained and compared):
  g08   RF gate 0.8   patches/*/rf_allseason/       exports *_<today>_g08.tif
  g06   RF gate 0.6   patches/*/rf_allseason_g06/   exports *_<today>_g06.tif

Each date has ONE base_water.tif (make_base), so the variant built last is the one in
QGIS as <date>_base_water.tif; the dated exports of both variants stay side by side,
and train_unet.py --export-suffix g08|g06 picks the right ones.
Hand layers (labels, overrides, done, exclude) are only read. June (2024-06-22) and
October (2023-10-04) are not rebuilt: they keep their own checked finals.

The blind date 2023-04-19 is built from the g06 variant only (fewer unsure pixels to
fix inside your done polygons), WITHOUT suffix, and serves as answer sheet for both.

Run from Matus/:
    .venv\\Scripts\\python.exe narrow_rivers\\reference_masks\\build_noisy_maps.py --variant g08
    .venv\\Scripts\\python.exe narrow_rivers\\reference_masks\\build_noisy_maps.py --variant g06
    .venv\\Scripts\\python.exe narrow_rivers\\reference_masks\\build_noisy_maps.py --blind
"""

import os, sys, argparse, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
TRAIN_DATES = ["2023-05-05", "2024-04-21", "2026-03-26", "2023-07-24", "2024-09-02", "2026-08-01"]
BLIND = "2023-04-19"
RF_DIR = {"g08": "rf_allseason", "g06": "rf_allseason_g06"}
SUMMER = "2024-06-22"


def newest_june_final():
    fdir = os.path.join(HERE, SUMMER, "final")
    c = [f for f in os.listdir(fdir) if f.startswith(f"{SUMMER}_final_") and f.endswith(".tif")]
    return os.path.join(fdir, max(c, key=lambda f: os.path.getmtime(os.path.join(fdir, f))))


def run(*args):
    r = subprocess.run([PY, *args], capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    keep = [l for l in r.stdout.splitlines()
            if any(k in l for k in ("base_water.tif:", "wrote final", "Export", "NOTE", "ERROR"))]
    for l in keep:
        print("   ", l.strip().encode("ascii", "replace").decode())
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-2000:])
        raise SystemExit(f"FAILED: {' '.join(args)}")


def build(date, rf_dir, suffix, channel):
    print(f"== {date}  ({rf_dir}{', suffix ' + suffix if suffix else ''})")
    run(os.path.join(HERE, "make_base.py"), "--date", date, "--channel", channel, "--rf-dir", rf_dir)
    run(os.path.join(HERE, "select_cells.py"), "--date", date, "--no-correct", "--keep-frac", "0",
        "--max-unsure", "0.15")
    run(os.path.join(HERE, "apply_overrides.py"), "--date", date,
        *(["--suffix", suffix] if suffix else []))
    with open(os.path.join(HERE, date, "base_variant.txt"), "a", encoding="utf-8") as f:
        f.write(f"variant {suffix or 'blind (g06)'}\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Rebuild the noisy reference maps for one RF-gate variant.")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--variant", choices=sorted(RF_DIR))
    g.add_argument("--blind", action="store_true", help=f"answer sheet for {BLIND} (g06, no suffix)")
    a = p.parse_args()
    ch = newest_june_final()
    print(f"channel rule from {os.path.basename(ch)}")
    if a.blind:
        build(BLIND, RF_DIR["g06"], None, ch)
    else:
        for d in TRAIN_DATES:
            build(d, RF_DIR[a.variant], a.variant, ch)
