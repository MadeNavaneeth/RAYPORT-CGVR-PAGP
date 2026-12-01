"""Two-factor analysis of the realisation data -- the answer to a reviewer objection.

The two-axis regression in findings F16 uses `%peak` and `work_removed` as regressors,
and a reviewer will (correctly) object that they are not independent: both are
consequences of choices the experimenter made. A regression with correlated regressors
gives coefficients you cannot interpret as effects.

But E10_robustness is very nearly a *factorial* design, which is a stronger analysis than
a regression:

    factor A = operating point   (image size x step count)  -> sets %peak
    factor B = cell size         (4, 8, 16, 32 voxels)      -> sets work_removed

Cell size barely moves %peak (38.3 vs 40.1 at 512^2), and image size barely moves
work_removed (89.7 vs 89.8). So the two factors are close to orthogonal BY DESIGN, and
the right analysis is a two-way decomposition, not a multiple regression.

One honest limitation is printed by this script rather than hidden: with a single
observation per cell, an interaction term is NOT estimable -- it is confounded with
residual error. An earlier regression reported R2 0.917 -> 0.927 by adding an interaction
term; that improvement is curvature fitting, not evidence of interaction.

    python analysis/factorial.py
    python analysis/factorial.py --md
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import model as M  # noqa: E402

# Cell-compatible experiments: E10 is the 32-config sweep, E13 its half-size replicate.
REPL_EXPERIMENTS = {"E10_robustness", "E13_replicate", "E14_rep_fill", "E15_rep_fill"}


def build() -> tuple[np.ndarray, list[str], list[str]]:
    """Return (realised matrix [A levels x B levels], A labels, B labels)."""
    runs = M.load_runs()
    excluded = M.load_excluded()

    def bad(run: dict) -> bool:
        if run["run"] in excluded:
            return True
        if any(str(x.get("throttled", "")) == "1" for x in run["rows"]):
            return True
        h = run["manifest"].get("health_at_start") or {}
        try:
            return float(h.get("temp_c", 0)) >= 80.0
        except (TypeError, ValueError):
            return False

    runs = [r for r in runs
            if r["manifest"].get("experiment") in REPL_EXPERIMENTS and not bad(r)]
    rows = M.pairs(runs)

    a_lv, b_lv = [], []
    cells: dict[tuple, list] = {}
    pcts: dict[str, list] = {}
    works: dict[str, list] = {}
    for r in rows:
        if r["pct_peak"] is None:
            continue
        # Factor A = image size. E10 has two step counts per image size; collapsing them
        # is deliberate: image size shifts %peak by ~35 pp, step count by only ~2-5 pp.
        # The residual matrix at the end shows whether that collapse is defensible.
        a = f"{int(r['w'])}px"
        b = str(r["brick"])
        cells.setdefault((a, b), []).append(r["realised"])
        pcts.setdefault(a, []).append(r["pct_peak"])
        works.setdefault(b, []).append(r["work"])

    a_lv = sorted(pcts, key=lambda s: int(s.replace("px", "")))
    b_lv = sorted(works, key=lambda s: int(s))
    if not a_lv or not b_lv:
        return np.zeros((0, 0)), [], []

    mat = np.full((len(a_lv), len(b_lv)), np.nan)
    for i, a in enumerate(a_lv):
        for j, b in enumerate(b_lv):
            vals = cells.get((a, b), [])
            if vals:
                mat[i, j] = float(np.mean(vals))
    return mat, a_lv, b_lv


def build_reps() -> tuple[dict[tuple[str, str], list[float]], list[str], list[str]]:
    """{(A,B): [one value per replicate run]}, plus level labels.

    A replicate is one benchmark RUN, not one step count. Within a run, the two step
    counts are different configurations, so they are averaged; treating them as replicates
    would inflate the error degrees of freedom and manufacture significance.
    """
    runs = M.load_runs()
    excluded = M.load_excluded()

    def bad(run: dict) -> bool:
        if run["run"] in excluded:
            return True
        if any(str(x.get("throttled", "")) == "1" for x in run["rows"]):
            return True
        h = run["manifest"].get("health_at_start") or {}
        try:
            return float(h.get("temp_c", 0)) >= 80.0
        except (TypeError, ValueError):
            return False

    runs = [r for r in runs
            if r["manifest"].get("experiment") in REPL_EXPERIMENTS and not bad(r)]
    rows = M.pairs(runs)

    per: dict[tuple[str, str], dict[str, list[float]]] = {}
    for r in rows:
        if r["pct_peak"] is None:
            continue
        a, b = f"{int(r['w'])}px", str(r["brick"])
        per.setdefault((a, b), {}).setdefault(r["run_id"], []).append(r["realised"])

    cells = {k: [sum(v) / len(v) for v in by_run.values()] for k, by_run in per.items()}
    a_lv = sorted({k[0] for k in cells}, key=lambda s: int(s.replace("px", "")))
    b_lv = sorted({k[1] for k in cells}, key=lambda s: int(s))
    return cells, a_lv, b_lv


# --------------------------------------------------------------- F distribution
def _betacf(a: float, b: float, x: float, itmax: int = 200, eps: float = 3e-9) -> float:
    """Continued fraction for the incomplete beta function (Numerical Recipes form)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta I_x(a,b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
             + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbeta) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbeta) * _betacf(b, a, 1.0 - x) / b


def f_sf(f: float, df1: float, df2: float) -> float:
    """P(F > f) for the F distribution."""
    if f <= 0:
        return 1.0
    return _betai(df2 / 2.0, df1 / 2.0, df2 / (df2 + df1 * f))


def f_crit(df1: float, df2: float, alpha: float = 0.05) -> float:
    """Critical F via bisection on the survival function."""
    lo, hi = 0.0, 1.0
    while f_sf(hi, df1, df2) > alpha and hi < 1e6:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f_sf(mid, df1, df2) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", action="store_true")
    args = ap.parse_args()

    mat, a_lv, b_lv = build()
    if mat.size == 0 or np.isnan(mat).any():
        print("need a complete factorial table (no missing cells); run E10_robustness")
        return 1

    print("realised fraction, cell size (columns) x image size (rows)")
    print("            " + "".join(f"{'brick ' + b:>12s}" for b in b_lv))
    for i, a in enumerate(a_lv):
        print(f"  {a:>8s}  " + "".join(f"{mat[i, j]*100:11.1f}%" for j in range(len(b_lv))))

    grand = mat.mean()
    row_eff = mat.mean(axis=1) - grand
    col_eff = mat.mean(axis=0) - grand
    fitted = grand + row_eff[:, None] + col_eff[None, :]
    resid = mat - fitted
    ss_tot = float(((mat - grand) ** 2).sum())
    ss_a = float(len(b_lv) * (row_eff ** 2).sum())
    ss_b = float(len(a_lv) * (col_eff ** 2).sum())
    ss_r = float((resid ** 2).sum())

    print(f"\nAdditive two-factor decomposition (grand mean {grand*100:.1f}%)")
    print(f"  factor A  image size (sets %peak)     SS {ss_a:8.4f}  {100*ss_a/ss_tot:5.1f}% of variance")
    print(f"  factor B  cell size (sets work)       SS {ss_b:8.4f}  {100*ss_b/ss_tot:5.1f}% of variance")
    print(f"  residual (interaction + noise)        SS {ss_r:8.4f}  {100*ss_r/ss_tot:5.1f}% of variance")
    print(f"  additive model R2 = {1 - ss_r/ss_tot:.3f}")

    print("\nmain effects")
    for a, e in zip(a_lv, row_eff):
        print(f"  A {a:>8s}: {e*100:+6.1f} pp")
    for b, e in zip(b_lv, col_eff):
        print(f"  B brick {b:>2s}: {e*100:+6.1f} pp")

    print("\nresidual matrix (structure here = the additive model is failing)")
    print("            " + "".join(f"{'':>12s}" for _ in b_lv))
    for i, a in enumerate(a_lv):
        print(f"  {a:>8s}  " + "".join(f"{resid[i, j]*100:+11.1f}" for j in range(len(b_lv))))

    # ---- interaction test, only meaningful with replicates
    cells, ra, rb = build_reps()
    reps = sorted({len(v) for v in cells.values()})
    print()
    if not cells or max(reps) < 2:
        print("INTERACTION IS NOT ESTIMABLE: one observation per cell, so any")
        print("interaction is confounded with residual error. Do not report an")
        print("interaction coefficient from this design.")
        print(f"replicates per cell: {max(reps) if reps else 0}")
        print("  Run the E10 matrix a second time to get n>=2.")
    else:
        n = min(reps)
        A, B = len(ra), len(rb)
        ybar = {}
        for a in ra:
            for b in rb:
                v = cells.get((a, b), [])
                if len(v) < n:
                    break
                ybar[(a, b)] = sum(v[:n]) / n
        if len(ybar) != A * B:
            print("incomplete replicate coverage; cannot run the ANOVA")
        else:
            grand = sum(ybar.values()) / (A * B)
            amarg = {a: sum(ybar[(a, b)] for b in rb) / B for a in ra}
            bmarg = {b: sum(ybar[(a, b)] for a in ra) / A for b in rb}
            ss_a = B * n * sum((amarg[a] - grand) ** 2 for a in ra)
            ss_b = A * n * sum((bmarg[b] - grand) ** 2 for b in rb)
            ss_ab = n * sum((ybar[(a, b)] - amarg[a] - bmarg[b] + grand) ** 2
                            for a in ra for b in rb)
            ss_e = 0.0
            for a in ra:
                for b in rb:
                    v = cells[(a, b)][:n]
                    m = sum(v) / n
                    ss_e += sum((x - m) ** 2 for x in v)
            df_a, df_b = A - 1, B - 1
            df_ab, df_e = df_a * df_b, A * B * (n - 1)
            ms_e = ss_e / df_e if df_e else float("nan")
            f_ab = (ss_ab / df_ab) / ms_e if df_ab and ms_e > 0 else float("nan")
            crit = f_crit(df_ab, df_e) if df_ab and df_e else float("nan")
            p = f_sf(f_ab, df_ab, df_e) if df_ab and df_e else float("nan")
            print(f"replicates per cell: n={n}   (interaction IS estimable)")
            print(f"  SS_A {ss_a:.4f}  SS_B {ss_b:.4f}  SS_AB {ss_ab:.4f}  SS_E {ss_e:.4f}")
            print(f"  F(AB) = {f_ab:.3f} on ({df_ab}, {df_e}) df   "
                  f"F_crit(0.05) = {crit:.3f}   p ~ {p:.4f}")
            verdict = ("SIGNIFICANT interaction - the additive model is inadequate"
                       if f_ab > crit else
                       "no significant interaction - the additive model holds")
            print(f"  => {verdict}")
            tot = ss_a + ss_b + ss_ab + ss_e
            print(f"  variance shares: A {100*ss_a/tot:.1f}%  B {100*ss_b/tot:.1f}%  "
                  f"AB {100*ss_ab/tot:.1f}%  error {100*ss_e/tot:.1f}%")
            print("\n  Caveat: with n=2 the error df is small (8) and the test has low power.")
            print("  A non-significant result means 'not detected', not 'absent'.")

    if args.md:
        print("\n| image | " + " | ".join(f"brick {b}" for b in b_lv) + " |")
        print("|---|" + "---|" * len(b_lv))
        for i, a in enumerate(a_lv):
            print(f"| {a} | " + " | ".join(f"{mat[i, j]*100:.1f}%" for j in range(len(b_lv))) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
