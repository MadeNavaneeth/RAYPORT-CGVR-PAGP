"""RayPort experiment harness.

Runs the configurations in spec/run_matrix.json, writes
experiments/<run-id>/results.csv + manifest.json, and computes image-quality
deltas against the dense reference.

    python analysis/bench.py --exp E1_smoke
    python analysis/bench.py --exp E2_ess_axis --reps 30

Design rules (see spec/effort_metric.md Ã‚Â§4):
  * never hand-edit results.csv
  * one JSON line per run is the only transport format
  * every run carries a manifest so a reviewer can reproduce it
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from imgdiff import read_ppm  # noqa: E402

# The harness must run unchanged on Colab/Kaggle (Linux) to reach the T4 and P100.
# Hardcoding ".exe" made it Windows-only, which would have blocked one of the
# study's three architecture axes.
EXE = ".exe" if os.name == "nt" else ""
BIN = {b: os.path.join(ROOT, "build", "raycast_" + b + EXE) for b in ("cpu", "cuda", "simd")}


def gpu_info() -> dict:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version,clocks.sm,clocks.max.sm,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20).stdout.strip().split(",")
        return {"gpu": out[0].strip(), "vram_mib": out[1].strip(),
                "driver": out[2].strip(), "clock_sm": out[3].strip(),
                "clock_max_sm": out[4].strip(), "temp_c": out[5].strip()}
    except Exception as e:  # nvidia-smi absent or busy
        return {"gpu": f"unavailable ({e})"}


def gpu_health() -> dict:
    """Temperature, pstate and clock -- sampled per configuration, not once.

    This exists because a throttled sweep silently produced a 4.75x measurement error
    (finding F15): identical work, 26.7 ms instead of 5.6 ms, because the GPU was at
    85 C with `SW Thermal Slowdown: Active`. Clock locking is unavailable without
    elevation, so temperature sampling is the only defence.
    """
    try:
        q = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu,pstate,clocks.sm,clocks.max.sm",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15).stdout.strip().split(",")
        return {"temp_c": int(q[0]), "pstate": q[1].strip(),
                "clock": int(q[2]), "clock_max": int(q[3])}
    except Exception:
        return {}


def git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, timeout=10).stdout.strip() or "no-git"
    except Exception:
        return "no-git"


def dist_stats(ms_all, fallback: float):
    """median, IQR, min, max from the per-rep timings the binary reports.

    The spec demands median + IQR over >=30 reps; a single number cannot be audited
    and is not what a reviewer will accept. The binaries emit every rep in `ms_all`
    precisely so this function Ã¢â‚¬â€ not the binary Ã¢â‚¬â€ owns the statistics.
    """
    if not ms_all:
        return fallback, float("nan"), float("nan"), float("nan"), 0
    s = sorted(float(x) for x in ms_all)
    n = len(s)
    med = s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])

    def pct(p):
        if n == 1:
            return s[0]
        k = (n - 1) * p
        lo, hi = int(k), min(int(k) + 1, n - 1)
        return s[lo] + (s[hi] - s[lo]) * (k - lo)

    return med, pct(0.75) - pct(0.25), s[0], s[-1], n


def parse_run(stdout: str) -> dict | None:
    """The binaries print exactly one JSON line; take the last one."""
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None


def psnr(a_path: str, b_path: str) -> tuple[float, int]:
    ia, ib = read_ppm(a_path).astype("int16"), read_ppm(b_path).astype("int16")
    if ia.shape != ib.shape:
        return float("nan"), -1
    d = ia - ib
    mse = float((d.astype("float64") ** 2).mean())
    mx = int(abs(d).max())
    return (float("inf") if mse == 0 else 10.0 * __import__("math").log10(255.0**2 / mse)), mx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", default=os.path.join(ROOT, "spec", "run_matrix.json"))
    ap.add_argument("--exp", default="E1_smoke")
    ap.add_argument("--reps", type=int, default=None, help="override the matrix's reps")
    ap.add_argument("--max-temp", type=int, default=80,
                    help="refuse to start above this GPU temperature (default 80 C)")
    ap.add_argument("--force", action="store_true",
                    help="run anyway despite temperature/pstate warnings")
    ap.add_argument("--cooldown", type=float, default=0.0,
                    help="seconds to idle between configurations. On a laptop chassis a "
                         "dense sweep heats the die faster than it can shed heat; without "
                         "this the later rows throttle (finding F15)")
    args = ap.parse_args()

    with open(args.matrix, "r", encoding="utf-8") as f:
        matrix = json.load(f)

    exp = next((e for e in matrix["experiments"] if e["id"] == args.exp), None)
    if exp is None:
        print(f"unknown experiment '{args.exp}'. Available: "
              f"{[e['id'] for e in matrix['experiments']]}")
        return 2

    reps = args.reps or exp.get("reps", matrix["reps"])
    warmup = exp.get("warmup", matrix.get("warmup", 0))
    # Experiment-level keys win; otherwise inherit from the matrix root.
    exp.setdefault("backends", matrix["backends"])
    exp.setdefault("cuda_blocks", matrix.get("cuda_blocks", [[16, 16]]))
    if exp.get("backends") is None:
        exp["backends"] = matrix["backends"]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    outdir = os.path.join(ROOT, "experiments", run_id)
    os.makedirs(outdir, exist_ok=True)

    manifest = {
        "run_id": run_id, "experiment": args.exp, "reps": reps,
        "git": git_sha(), "host": platform.node(), "python": platform.python_version(),
        "started_utc": datetime.now(timezone.utc).isoformat(), **gpu_info(),
    }
    with open(os.path.join(outdir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"run {run_id}  gpu={manifest['gpu']}  clock={manifest.get('clock_sm')}MHz  reps={reps}")

    # ---- thermal gate. Only relevant when the experiment actually uses the GPU: the
    # SIMD/CPU rungs are blocked for no reason if the card happens to be hot from
    # something else, which is exactly what happened the first time this ran.
    uses_gpu = "cuda" in exp["backends"]
    h0 = gpu_health() if uses_gpu else {}
    if h0:
        too_hot = h0["temp_c"] >= args.max_temp
        idle = h0["pstate"] != "P0" or h0["clock"] < 0.75 * h0["clock_max"]
        if too_hot:
            print("\nWARNING: GPU above the measurement limit:")
            print(f"  {h0['temp_c']} C (limit {args.max_temp}), pstate {h0['pstate']}, "
                  f"clock {h0['clock']}/{h0['clock_max']} MHz")
            print("  At this temperature the card throttles and timings inflate by a")
            print("  large factor (finding F15: 4.75x on identical work).")
            print("  Let it cool, then re-run. Check for background GPU users:")
            print("    nvidia-smi --query-compute-apps=pid,process_name --format=csv")
            if not args.force:
                print("\nAborting. Use --force only to reproduce a known-bad run.")
                return 3
            print("  --force given: proceeding. Rows will be flagged throttled=1.")
        elif idle:
            print(f"note: GPU looks idle ({h0['clock']}/{h0['clock_max']} MHz, "
                  f"{h0['pstate']}, {h0['temp_c']} C).")
            print("      Warm-up absorbs the ramp; burn in first if the first")
            print("      configurations matter.")
    manifest["health_at_start"] = h0
    with open(os.path.join(outdir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    rows: list[dict] = []
    ess_list = exp["ess"]
    # dense first: it is the reference every other row is scored against
    ess_list = sorted(ess_list, key=lambda e: 0 if e == "dense" else 1)

    for vol in exp["volumes"]:
        # A volume entry may be a plain path, or an object carrying its own brick
        # size. The latter exists because F7/F10 established that brick size in
        # WORLD units is the parameter that must be held constant across
        # resolutions -- an entry that cannot express that cannot be a controlled
        # experiment.
        if isinstance(vol, dict):
            vol_path_rel = vol["path"]
            vol_brick = vol.get("brick")
        else:
            vol_path_rel = vol
            vol_brick = None
        vol_path = os.path.join(ROOT, vol_path_rel.replace("/", os.sep))
        if not os.path.exists(vol_path):
            print(f"  skip (missing volume) {vol_path_rel}")
            continue
        vtag = os.path.splitext(os.path.basename(vol_path_rel))[0]
        for (w, h) in exp["images"]:
            for samples in exp["samples"]:
                for backend in exp["backends"]:
                    blocks = exp.get("cuda_blocks", [[16, 16]]) if backend == "cuda" else [[0, 0]]
                    for (bx, by) in blocks:
                        for ess in ess_list:
                            tag = f"{vtag}_{w}x{h}_s{samples}_{ess}"
                            # Brick size must appear in the tag: a robustness sweep reuses
                            # one volume path with several brick sizes, and without this the
                            # rows and image filenames collide.
                            if vol_brick is not None and ess != "dense":
                                tag += f"_br{vol_brick}"
                            if backend == "cuda":
                                tag += f"_b{bx}x{by}"
                            img = os.path.join(outdir, f"{backend}_{tag}.ppm")
                            cmd = [BIN[backend], "--volume", vol_path, "--out", img,
                                   "--ess", ess, "--width", str(w), "--height", str(h),
                                   "--samples", str(samples), "--reps", str(reps),
                                   "--warmup", str(warmup)]
                            if backend == "cuda":
                                cmd += ["--blockx", str(bx), "--blocky", str(by)]
                            dil = exp.get("brick_dilate")
                            if dil is not None and ess != "dense":
                                cmd += ["--brick-dilate", str(dil)]
                            if vol_brick is not None and ess != "dense":
                                cmd += ["--brick", str(vol_brick)]
                            hh = gpu_health() if uses_gpu else {}
                            t0 = time.time()
                            p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
                            wall = time.time() - t0
                            rec = parse_run(p.stdout)
                            if rec is None:
                                print(f"  FAIL {backend}/{tag}: {p.stderr.strip()[:200]}")
                                rows.append({"backend": backend, "tag": tag, "status": "failed",
                                             "error": p.stderr.strip()[:300]})
                                continue
                            unimplemented = "not implemented yet" in p.stderr
                            med, iqr, mn, mx, nrep = dist_stats(rec.get("ms_all"), rec.get("ms"))
                            rows.append({
                                "backend": backend, "tag": tag, "volume": vol_path_rel,
                                "n": rec.get("n"), "width": w, "height": h,
                                "samples": samples, "ess": ess,
                                "brick": rec.get("brick"), "dilate": rec.get("dilate"),
                                "block": rec.get("block", ""),
                                "ms": med, "ms_median": med, "ms_iqr": round(iqr, 4),
                                "ms_min": mn, "ms_max": mx, "n_reps": nrep,
                                "lookups": rec.get("lookups"), "mtpl": rec.get("mtpl"),
                                "temp_c": hh.get("temp_c"),
                                "throttled": "1" if hh.get("temp_c", 0) >= args.max_temp else "0",
                                "l2_mb": rec.get("l2_mb"), "sm_count": rec.get("sm_count"),
                                "peak_gbps": rec.get("peak_gbps"),
                                "volume_mb": rec.get("volume_mb"),
                                "demand_gbps": rec.get("demand_gbps"),
                                "pct_peak": rec.get("pct_peak"),
                                "sum": rec.get("sum"), "image": os.path.relpath(img, ROOT),
                                "wall_s": round(wall, 3),
                                "status": "unimplemented" if unimplemented else "ok",
                            })
                            print(f"  {backend:5s} {tag:44s} {med:9.3f} ms"
                                  f"  (iqr {iqr:7.3f}, n={nrep})"
                                  f"{'  [ESS not implemented Ã¢â‚¬â€ fell back to dense]' if unimplemented else ''}")

                            # Let the die shed heat before the next configuration.
                            # Sleeping here rather than between whole experiment runs is
                            # what keeps a 32-config sweep inside the thermal budget.
                            if args.cooldown > 0:
                                time.sleep(args.cooldown)

    # ---- post-process: image quality vs dense, same backend
    ref = {}
    for r in rows:
        if r.get("ess") == "dense" and r.get("status") == "ok":
            ref[(r["backend"], r["volume"], r["width"], r["height"], r["samples"], r.get("block", ""))] = r["image"]
    for r in rows:
        if r.get("status") != "ok":
            continue
        key = (r["backend"], r["volume"], r["width"], r["height"], r["samples"], r.get("block", ""))
        if r["ess"] != "dense" and key in ref:
            p, mx = psnr(ref[key], r["image"])
            r["psnr_vs_dense"], r["maxdiff_vs_dense"] = p, mx

    # ---- post-process: cross-backend equivalence, same config
    # Tags carry a backend prefix and, for CUDA, a "_b16x16" block suffix. Canonicalise
    # both away or the pairing silently produces empty columns.
    def canon(tag: str) -> str:
        t = tag
        for p in ("cpu_", "cuda_", "openacc_", "mpi_", "numba_", "simd_"):
            if t.startswith(p):
                t = t[len(p):]
                break
        return __import__("re").sub(r"_b\d+x\d+$", "", t)

    by_tag: dict[str, dict] = {}
    for r in rows:
        if r.get("status") == "ok":
            by_tag.setdefault(canon(r["tag"]), {})[r["backend"]] = r
    for r in rows:
        if r.get("status") != "ok" or r["ess"] != "dense":
            continue
        twin = by_tag.get(canon(r["tag"]), {}).get("cuda")
        if twin is not None and twin is not r:
            p, mx = psnr(twin["image"], r["image"])
            r["psnr_vs_cuda"], r["maxdiff_vs_cuda"] = p, mx

    # ---- equivalence against the CPU reference, for EVERY other backend.
    # Generalised when the SIMD rung landed: a third independent implementation has to be
    # checked too, and hardcoding "cuda" silently skipped it.
    for r in rows:
        if r.get("status") != "ok" or r["backend"] == "cpu":
            continue
        ref = by_tag.get(canon(r["tag"]), {}).get("cpu")
        if ref is not None and ref is not r:
            p, mx = psnr(ref["image"], r["image"])
            r["psnr_vs_cpu"], r["maxdiff_vs_cpu"] = p, mx

    # ---- post-process: cross-backend WORK equivalence.
    # `lookups` (trilinear samples executed) must agree across backends for the same
    # configuration, because it is a count of work, not a timing. It is NOT required
    # to be bit-identical: ray-march accumulation rounds slightly differently on CPU
    # and GPU, so a ray sitting on the early-termination threshold can take one extra
    # step (measured: 1 part in 18.7 million). The gate is therefore relative, at
    # 1e-4 -- loose enough to ignore that, tight enough to catch a real divergence,
    # such as the 4/3 warm-up bug this check was written to find.
    WORK_REL_TOL = 1e-4
    lookups_mismatch = []
    for r in rows:
        if r.get("status") != "ok" or r.get("lookups") is None:
            continue
        twin = by_tag.get(canon(r["tag"]), {}).get("cuda" if r["backend"] == "cpu" else "cpu")
        if twin is None or twin.get("lookups") is None:
            continue
        a, b = int(r["lookups"]), int(twin["lookups"])
        rel = abs(a - b) / max(1, max(a, b))
        r["lookups_match"] = "1" if rel <= WORK_REL_TOL else "0"
        if rel > WORK_REL_TOL:
            lookups_mismatch.append((r["backend"], r["tag"], a, b, rel))
    if lookups_mismatch:
        print("\nWORK MISMATCH (trilinear sample counts differ by >1e-4 across "
              "backends -- the backends are not running the same algorithm):")
        for backend, tag, mine, theirs, rel in lookups_mismatch:
            print(f"  {backend:5s} {tag:44s} {mine} vs {theirs}  (rel {rel:.2e})")

    cols = ["backend", "tag", "volume", "n", "width", "height", "samples", "ess",
            "brick", "dilate", "block",
            "ms", "ms_median", "ms_iqr", "ms_min", "ms_max", "n_reps",
            "lookups", "lookups_match", "mtpl", "temp_c", "throttled",
            "l2_mb", "sm_count", "peak_gbps", "volume_mb", "demand_gbps", "pct_peak",
            "psnr_vs_dense", "maxdiff_vs_dense",
            "psnr_vs_cpu", "maxdiff_vs_cpu",
            "psnr_vs_cuda", "maxdiff_vs_cuda", "sum", "wall_s", "status", "image"]
    csv_path = os.path.join(outdir, "results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wtr.writeheader()
        wtr.writerows(rows)

    print(f"\n{len(rows)} rows -> {os.path.relpath(csv_path, ROOT)}")
    print(f"manifest   -> experiments/{run_id}/manifest.json")

    temps = [r["temp_c"] for r in rows if isinstance(r.get("temp_c"), int)]
    hot_rows = sum(1 for r in rows if r.get("throttled") == "1")
    if temps:
        print(f"GPU temp over the sweep: {min(temps)}-{max(temps)} C "
              f"(limit {args.max_temp}); {hot_rows} row(s) at or above the limit")
    if hot_rows:
        print("WARNING: some rows were measured while thermally throttled. Their timings")
        print("         are not comparable with cool-run data (finding F15) - re-run")
        print("         after cooldown before using them.")
    bad = [r for r in rows if r.get("status") == "failed"]
    if bad:
        print(f"WARNING: {len(bad)} failed rows")
        return 1
    if lookups_mismatch:
        print("FAIL: cross-backend work mismatch (see above)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
