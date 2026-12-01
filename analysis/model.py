"""Cross-device test of F12: does ESS realisation track the roofline position?

F12 was measured on ONE GPU (RTX 3070 Ti Laptop). The generalisable claim is

    realised  â‰ˆ  a Â· pct_peak  +  b        (fraction of removed work banked as time,
                                            against the baseline's distance from peak)

On the 3070 Ti the four measured points give a â‰ˆ 0.7-0.8. Whether that is a property
of GPU volume rendering or of this one card is exactly the question a reviewer will
ask, and it is answerable by running the same matrix on a T4 or P100 and re-running
this script.

    python analysis/model.py
    python analysis/model.py --md        # emit a markdown table for pasting

Reads every experiments/*/results.csv that has a manifest, so adding a device is
purely additive: copy its experiments/ directory in and re-run.

Caveat, stated here so it is not forgotten: a straight-line fit through points from
*one* operating-point sweep (E9) is a within-device relationship. Only a second
device turns it into a claim. The script reports n and RÂ² and refuses to be more
confident than the data.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def load_excluded() -> dict[str, str]:
    """Run ids listed in spec/EXCLUDED.txt, with their reasons."""
    path = os.path.join(ROOT, "spec", "EXCLUDED.txt")
    out: dict[str, str] = {}
    if not os.path.isfile(path):
        return out
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            rid, _, why = ln.partition("#")
            rid = rid.strip()
            if rid:
                out[rid] = why.strip() or "no reason given"
    return out


def load_runs() -> list[dict]:
    """Every (manifest, rows) pair under experiments/."""
    runs = []
    exp_root = os.path.join(ROOT, "experiments")
    if not os.path.isdir(exp_root):
        return runs
    for name in sorted(os.listdir(exp_root)):
        d = os.path.join(exp_root, name)
        man_p = os.path.join(d, "manifest.json")
        csv_p = os.path.join(d, "results.csv")
        if not (os.path.isfile(man_p) and os.path.isfile(csv_p)):
            continue
        with open(man_p, "r", encoding="utf-8") as f:
            man = json.load(f)
        rows = []
        with open(csv_p, "r", encoding="utf-8") as f:
            hdr = f.readline().strip().split(",")
            for line in f:
                vals = line.rstrip("\n").split(",")
                if len(vals) != len(hdr):
                    continue
                rows.append(dict(zip(hdr, vals)))
        runs.append({"run": name, "manifest": man, "rows": rows})
    return runs


def _f(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def pairs(runs: list[dict]) -> list[dict]:
    """(dense, ess) pairs sharing device/volume/image/samples. One row per comparison."""
    out = []
    for run in runs:
        gpu = (run["manifest"].get("experiment", "?"), run["manifest"].get("gpu", "unknown"))
        groups: dict[tuple, list[dict]] = defaultdict(list)
        for r in run["rows"]:
            if r.get("status") != "ok":
                continue
            if _f(r.get("ms_median")) is None or _f(r.get("lookups")) is None:
                continue
            key = (r["backend"], r["volume"], r["width"], r["height"], r["samples"])
            groups[key].append(r)
        for key, grp in groups.items():
            dense = next((g for g in grp if g["ess"] == "dense"), None)
            if dense is None:
                continue
            d_ms, d_lk = _f(dense["ms_median"]), _f(dense["lookups"])
            if not d_ms or not d_lk:
                continue
            pct = _f(dense.get("pct_peak"))
            for g in grp:
                if g["ess"] == "dense":
                    continue
                b_ms, b_lk = _f(g["ms_median"]), _f(g["lookups"])
                if not b_ms or not b_lk:
                    continue
                work = 1.0 - b_lk / d_lk
                if work <= 0.05:          # nothing removed; ratio is meaningless
                    continue
                time = 1.0 - b_ms / d_ms
                out.append({
                    "run_id": run["run"], "experiment": gpu[0], "device": gpu[1],
                    "backend": g["backend"], "volume": os.path.basename(g["volume"]),
                    "w": g["width"], "ess": g["ess"], "brick": g.get("brick", ""),
                    "dilate": g.get("dilate", ""),
                    "work": work, "time": time, "realised": time / work,
                    "pct_peak": pct,
                })
    return out


def fit(rows: list[dict]) -> dict | None:
    """Least squares of realised against pct_peak (both as fractions)."""
    pts = [(r["pct_peak"] / 100.0, r["realised"]) for r in rows if r["pct_peak"] is not None]
    if len(pts) < 3:
        return None
    x = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    a, b = np.polyfit(x, y, 1)
    yhat = a * x + b
    ss_res = float(((y - yhat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {"a": float(a), "b": float(b),
            "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
            "n": len(pts), "x": x, "y": y}


def fit_multi(rows: list[dict], interaction: bool = False) -> dict | None:
    """Two-axis fit: realised ~ %peak + work_removed (+ interaction).

    F16 showed the one-axis fit collapses (R2 0.28) once cell size varies, because the
    traversal cost that coarsening cells introduces is a second mechanism. This is the
    fit the paper quotes, so it has to live in a committed script -- a coefficient in
    the text that no tool reproduces is exactly what an artifact review rejects.
    """
    pts = [r for r in rows if r["pct_peak"] is not None]
    if len(pts) < 4:
        return None
    pct = np.array([r["pct_peak"] / 100.0 for r in pts])
    work = np.array([r["work"] for r in pts])
    y = np.array([r["realised"] for r in pts])
    cols = [pct, work]
    if interaction:
        cols.append(pct * work)
    X = np.column_stack(cols + [np.ones(len(y))])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ coef
    ss_res = float(((y - yhat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {"n": len(y), "coef": coef,
            "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
            "interaction": interaction}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", action="store_true", help="emit markdown")
    ap.add_argument("--exp", default=None,
                    help="restrict to one experiment id, e.g. E10_robustness. Pooling "
                         "every run mixes controlled sweeps with one-off configs and "
                         "produces a fit that describes nothing.")
    ap.add_argument("--allow-lossy", action="store_true",
                    help="include dilate=0 (lossy) configurations. They are excluded by "
                         "default: a lossy skip is a different implementation, not a "
                         "different operating point")
    args = ap.parse_args()

    runs = load_runs()

    # Drop thermally throttled runs BEFORE any fitting. bench.py flags rows with
    # throttled=1 and records the starting temperature; either signal disqualifies the
    # whole run, because a throttled machine produces internally consistent numbers that
    # are wrong by a large factor (F15). Silently averaging them in is how a paper gets
    # a coefficient that nobody can reproduce.
    def throttled(run: dict) -> bool:
        if any(str(x.get("throttled", "")) == "1" for x in run["rows"]):
            return True
        h = run["manifest"].get("health_at_start") or {}
        try:
            return float(h.get("temp_c", 0)) >= 80.0
        except (TypeError, ValueError):
            return False

    bad = [r for r in runs if throttled(r)]
    if bad:
        names = ", ".join(r["run"] for r in bad[:4])
        more = "" if len(bad) <= 4 else f" (+{len(bad)-4} more)"
        print(f"excluded {len(bad)} thermally throttled run(s): {names}{more}")
        keep_ids = {r["run"] for r in runs if not throttled(r)}
        runs = [r for r in runs if r["run"] in keep_ids]

    # Explicit, reasoned exclusions. Necessary because a run made before the thermal
    # guard existed carries no self-flagging evidence at all.
    excluded = load_excluded()
    hit = [r["run"] for r in runs if r["run"] in excluded]
    if hit:
        print(f"excluded {len(hit)} run(s) listed in spec/EXCLUDED.txt:")
        for rid in hit:
            print(f"  {rid}: {excluded[rid][:90]}")
        runs = [r for r in runs if r["run"] not in excluded]

    if args.exp:
        runs = [r for r in runs if r["manifest"].get("experiment") == args.exp]
    if not runs:
        print("no runs found under experiments/ - run analysis/bench.py first")
        return 1

    rows = pairs(runs)
    dropped = 0
    if not args.allow_lossy:
        keep = [r for r in rows if str(r.get("dilate", "")) != "0"]
        dropped = len(rows) - len(keep)
        rows = keep
    if dropped:
        print(f"excluded {dropped} row(s) from dilate=0 (lossy) runs; "
              f"--allow-lossy to include them")
    if not rows:
        print("no (dense, ESS) pairs with non-trivial work removal found")
        return 1

    devices = sorted({r["device"] for r in rows})
    print(f"{len(runs)} run(s), {len(rows)} comparable pairs, "
          f"{len(devices)} device(s)")
    for d in devices:
        n = sum(1 for r in rows if r["device"] == d)
        print(f"  {d}  ({n} pairs)")

    # ---- per-device, per-operating-point summary
    # ASCII only in everything printed: the Windows console is cp1252 and a stray
    # em-dash or warning glyph raises UnicodeEncodeError mid-report.
    print("\nrealised fraction vs baseline roofline position")
    print(f"{'device':34s} {'backend':7s} {'%peak':>7s} {'work':>7s} {'time':>7s} {'realised':>9s}")
    seen = set()
    for r in sorted(rows, key=lambda r: (r["device"], r["backend"], r["pct_peak"] or 0)):
        pct = "-" if r["pct_peak"] is None else f"{r['pct_peak']:.1f}"
        key = (r["device"], r["backend"], r["volume"], r["w"], pct)
        if key in seen:
            continue
        seen.add(key)
        print(f"{r['device'][:34]:34s} {r['backend']:7s} {pct:>7s} "
              f"{r['work']*100:6.1f}% {r['time']*100:6.1f}% {r['realised']*100:8.1f}%")

    # ---- the generalisation test
    res = fit(rows)
    print()
    if res is None:
        print("Not enough points to fit. Need >= 3 pairs carrying pct_peak.")
        return 0

    print("FIT   realised = a * pct_peak + b")
    print(f"      a = {res['a']:.3f}   b = {res['b']:.3f}   R2 = {res['r2']:.3f}   n = {res['n']}")
    print(f"      => at full roofline (100%) the model predicts "
          f"{100.0*(res['a']+res['b']):.0f}% realisation; at 40% it predicts "
          f"{100.0*(res['a']*0.4+res['b']):.0f}%.")

    # ---- F16: is one axis enough?
    bricks = sorted({str(r.get("brick", "")) for r in rows if r.get("brick") not in (None, "")})
    two = fit_multi(rows)
    inter = fit_multi(rows, interaction=True)
    if two:
        print()
        print("TWO-AXIS MODEL  (F16: one axis is insufficient once cell size varies)")
        print(f"      realised = {two['coef'][0]:.3f}*pct_peak "
              f"+ {two['coef'][1]:+.3f}*work_removed + {two['coef'][2]:+.3f}")
        print(f"      R2 = {two['r2']:.3f}  (one axis: {res['r2']:.3f})   n = {two['n']}")
        if inter:
            c = inter["coef"]
            print(f"      with interaction: + {c[2]:+.3f}*(pct*work)"
                  f"   R2 = {inter['r2']:.3f}")
        if len(bricks) > 1:
            print(f"      cell sizes present: {', '.join(bricks)} -> the one-axis number")
            print(f"      above is NOT interpretable across these; quote the two-axis fit.")
        for tag, wv in (("roofline, work 95%", 0.95), ("roofline, work 43%", 0.43),
                        ("40% peak, work 43%", 0.43)):
            pk = 0.85 if wv == 0.95 or "roofline" in tag else 0.40
            pred = two["coef"][0] * pk + two["coef"][1] * wv + two["coef"][2]
            print(f"        at {tag:22s} -> realised {pred:+.2f}")
    if len(devices) < 2:
        print("\n  WARNING: WITHIN-DEVICE ONLY. One architecture cannot distinguish")
        print("  'GPU volume rendering behaves this way' from 'this card behaves this way'.")
        print("  Run the same matrix on a T4/P100, drop its experiments/ directory in,")
        print("  and re-run this script. That single step is what turns F12 into a claim.")
    else:
        print(f"\n  {len(devices)} devices: this is now a cross-architecture fit.")
        spans = {d: (min(r['pct_peak'] for r in rows if r['device'] == d and r['pct_peak'] is not None),
                     max(r['pct_peak'] for r in rows if r['device'] == d and r['pct_peak'] is not None))
                 for d in devices}
        print("  per-device %peak span: " +
              ", ".join(f"{d[:20]} {lo:.0f}-{hi:.0f}%" for d, (lo, hi) in spans.items()))
        print("  Check the residuals per device before believing the slope: if one device")
        print("  sits systematically above the line, the relationship is not universal.")

    if args.md:
        print("\n| device | backend | %peak | work removed | time saved | realised |")
        print("|---|---|---|---|---|---|")
        for r in sorted(rows, key=lambda r: (r["device"], r["pct_peak"] or 0)):
            pct = "-" if r["pct_peak"] is None else f"{r['pct_peak']:.1f}%"
            print(f"| {r['device'][:30]} | {r['backend']} | {pct} | "
                  f"{r['work']*100:.1f}% | {r['time']*100:.1f}% | {r['realised']*100:.1f}% |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
