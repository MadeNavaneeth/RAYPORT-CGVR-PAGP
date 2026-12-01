"""Compare two PPM (P6) renders and report the equivalence verdict.

This is the tool behind the paper's contribution-1 claim ("all five models
produce the same image"). It must be boring and trustworthy: no cleverness,
no tolerance fudging.

Usage:
    python imgdiff.py a.ppm b.ppm [--tol 1]

Exit code 0 = within tolerance, 1 = outside. That makes it usable directly as
the gate in analysis/bench.py and in CI.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np


def read_ppm(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        raw = f.read()

    # P6 header: magic, width, height, maxval, separated by whitespace.
    pos, fields = 0, []
    while len(fields) < 4:
        while pos < len(raw) and raw[pos : pos + 1].isspace():
            pos += 1
        if pos < len(raw) and raw[pos : pos + 1] == b"#":      # comment line
            while pos < len(raw) and raw[pos : pos + 1] != b"\n":
                pos += 1
            continue
        start = pos
        while pos < len(raw) and not raw[pos : pos + 1].isspace():
            pos += 1
        fields.append(raw[start:pos])

    if fields[0] != b"P6":
        raise ValueError(f"{path}: not a binary PPM (P6), got {fields[0]!r}")
    w, h, maxval = int(fields[1]), int(fields[2]), int(fields[3])
    if maxval != 255:
        raise ValueError(f"{path}: only 8-bit PPM supported (maxval={maxval})")

    pos += 1  # single whitespace after maxval
    expected = w * h * 3
    data = raw[pos : pos + expected]
    if len(data) != expected:
        raise ValueError(f"{path}: expected {expected} payload bytes, got {len(data)}")
    return np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--tol", type=int, default=1,
                    help="max permitted per-channel difference in 8-bit levels")
    a = ap.parse_args()

    ia, ib = read_ppm(a.a), read_ppm(a.b)
    if ia.shape != ib.shape:
        print(f"MISMATCH shape {ia.shape} vs {ib.shape}")
        return 1

    diff = np.abs(ia.astype(np.int16) - ib.astype(np.int16))
    maxd = int(diff.max())
    meand = float(diff.mean())
    frac = float((diff > a.tol).mean())

    mse = float((diff.astype(np.float64) ** 2).mean())
    psnr = float("inf") if mse == 0.0 else 10.0 * np.log10((255.0**2) / mse)

    verdict = "PASS" if maxd <= a.tol else "FAIL"
    print(f"{a.a} vs {a.b}")
    print(f"  size       {ia.shape[1]}x{ia.shape[0]}")
    print(f"  max diff   {maxd}")
    print(f"  mean diff  {meand:.6f}")
    print(f"  >tol frac  {frac:.6%}")
    print(f"  PSNR       {psnr:.2f} dB")
    print(f"  verdict    {verdict} (tol={a.tol})")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
