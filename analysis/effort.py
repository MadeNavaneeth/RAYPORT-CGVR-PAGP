"""Effort instrument — all three dimensions, machine-readable.

Contribution #2 of the paper is the *effort* axis. It needs three numbers per
implementation, and none of them may be assembled by hand:

    A. lines of code      measured here, from source, non-blank non-comment
    B. distinct concepts  read from spec/effort_data.csv (a closed 20-item list)
    C. developer hours    read from spec/hours.csv (commit-timestamped, per person)

Anything typed by hand into a paper table drifts from the evidence. Run this instead:

    python analysis/effort.py            # table
    python analysis/effort.py --md       # markdown for the manuscript

Two implementation notes that the correctness of dimension A depends on:

  * Comments are stripped in a LINE-PRESERVING way. A naive `re.sub` over `/* */`
    collapses newlines, which shifts every subsequent line index and silently
    mis-attributes the RP_KERNEL_BEGIN/END regions. This file had exactly that bug.
  * Markers are located in the RAW text, before stripping. The markers live inside
    `//` comments, so stripping first would delete them and report zero kernel lines.

All printed output is ASCII: the Windows console is cp1252 and an em dash in a
format string raises UnicodeEncodeError halfway through the table.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BACKENDS = ["cpu", "cuda", "openacc", "mpi", "numba", "simd"]
BACKEND_DIRS = {b: [f"kernels/{b}"] for b in BACKENDS}
COMMON_DIRS = ["kernels/common"]
EXTS = {".cpp", ".cu", ".hpp", ".h", ".py", ".cuh"}
BEGIN, END = "RP_KERNEL_BEGIN", "RP_KERNEL_END"


# --------------------------------------------------------------------- stripping
def strip_c_like_lines(text: str) -> list[str]:
    """Strip // and /* */ comments, keeping one output line per input line."""
    out: list[str] = []
    in_block = False
    for ln in text.splitlines():
        buf: list[str] = []
        i = 0
        while i < len(ln):
            if in_block:
                if ln.startswith("*/", i):
                    in_block = False
                    i += 2
                else:
                    i += 1
            else:
                if ln.startswith("/*", i):
                    in_block = True
                    i += 2
                elif ln.startswith("//", i):
                    break
                else:
                    buf.append(ln[i])
                    i += 1
        out.append("".join(buf))
    return out


def strip_py_lines(text: str) -> list[str]:
    """Strip # comments and triple-quoted blocks, keeping line count stable."""
    out: list[str] = []
    quote: str | None = None
    for ln in text.splitlines():
        if quote is None:
            m = ln.find('"""')
            m2 = ln.find("'''")
            k = m if (m != -1 and (m2 == -1 or m < m2)) else m2
            if k != -1:
                quote = ln[k:k + 3]
                head = ln[:k]
                rest = ln[k + 3:]
                if quote in rest:
                    quote = None
                    ln = head + rest.split(quote, 1)[1]
                else:
                    ln = head
            out.append(ln.split("#", 1)[0])
        else:
            if quote in ln:
                ln = ln.split(quote, 1)[1]
                quote = None
                out.append(ln.split("#", 1)[0])
            else:
                out.append("")
    return out


def count_file(text: str, ext: str) -> tuple[int, int]:
    """(total non-blank non-comment lines, lines inside RP_KERNEL_* regions)."""
    raw = text.splitlines()
    stripped = strip_py_lines(text) if ext == ".py" else strip_c_like_lines(text)

    # 1. find marker regions in the RAW lines (markers are themselves comments)
    regions: list[tuple[int, int]] = []
    depth, start = 0, 0
    for i, ln in enumerate(raw):
        if BEGIN in ln:
            depth += 1
            if depth == 1:
                start = i
        elif END in ln:
            depth = max(0, depth - 1)
            if depth == 0:
                regions.append((start + 1, i))

    # 2. count non-blank stripped lines; attribute those inside regions to kernel
    total = sum(1 for ln in stripped if ln.strip())
    kernel = 0
    for a, b in regions:
        for i in range(a, min(b, len(stripped))):
            if stripped[i].strip():
                kernel += 1
    return total, kernel


def loc(dirs: list[str]) -> tuple[int, int, int]:
    total = kernel = files = 0
    for d in dirs:
        absd = os.path.join(ROOT, d.replace("/", os.sep))
        if not os.path.isdir(absd):
            continue
        for dp, _dn, names in os.walk(absd):
            for nm in sorted(names):
                ext = os.path.splitext(nm)[1].lower()
                if ext not in EXTS:
                    continue
                with open(os.path.join(dp, nm), "r", encoding="utf-8",
                          errors="replace") as f:
                    t, k = count_file(f.read(), ext)
                total += t
                kernel += k
                files += 1
    return total, kernel, files


# ------------------------------------------------------------------- dimension B
def concepts() -> tuple[dict[str, int | None], int, int]:
    """({backend: required-count or None}, required-count, list length)."""
    path = os.path.join(ROOT, "spec", "effort_data.csv")
    required = {b: 0 for b in BACKENDS}
    scored = {b: 0 for b in BACKENDS}
    n_items = 0
    if not os.path.isfile(path):
        return {b: None for b in BACKENDS}, 0, 0
    with open(path, "r", encoding="utf-8") as f:
        rd = csv.DictReader(ln for ln in f
                            if ln.strip() and not ln.lstrip().startswith("#"))
        for row in rd:
            n_items += 1
            for b in BACKENDS:
                v = (row.get(b) or "").strip()
                if v in ("0", "1"):
                    scored[b] += 1
                    if v == "1":
                        required[b] += 1
    # Only report a count when EVERY item is scored. A partial count understates
    # effort and biases the very comparison the paper rests on.
    out = {b: (required[b] if n_items and scored[b] == n_items else None)
           for b in BACKENDS}
    return out, n_items, n_items


# ------------------------------------------------------------------- dimension C
def hours() -> dict[str, tuple[float, float, int]]:
    path = os.path.join(ROOT, "spec", "hours.csv")
    agg: dict[str, list] = {b: [0.0, 0.0, 0] for b in BACKENDS}
    if not os.path.isfile(path):
        return {b: (0.0, 0.0, 0) for b in BACKENDS}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            b = (row.get("backend") or "").strip()
            if b not in agg:
                continue
            agg[b][2] += 1
            for i, k in enumerate(("productive_h", "blocked_h")):
                try:
                    agg[b][i] += float(row.get(k) or 0)
                except ValueError:
                    pass
    return {b: (v[0], v[1], v[2]) for b, v in agg.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", action="store_true")
    args = ap.parse_args()

    ccount, n_items = concepts()[0], concepts()[1]
    hrs = hours()

    rows = []
    for b in BACKENDS:
        total, kernel, files = loc(BACKEND_DIRS[b])
        present = files > 0
        rows.append(dict(backend=b, present=present, loc=total, kernel=kernel,
                         concepts=ccount[b],
                         prod=hrs[b][0], blocked=hrs[b][1], entries=hrs[b][2]))
    ct, ck, cf = loc(COMMON_DIRS)

    if args.md:
        print(f"| backend | LOC total | LOC kernel | concepts (/{n_items}) | "
              f"hours productive | hours blocked |")
        print("|---|---|---|---|---|---|")
        for r in rows:
            if not r["present"]:
                print(f"| {r['backend']} | - | - | - | - | - |")
                continue
            c = "not scored" if r["concepts"] is None else str(r["concepts"])
            print(f"| {r['backend']} | {r['loc']} | {r['kernel']} | {c} | "
                  f"{r['prod']:.1f} | {r['blocked']:.1f} |")
        print(f"| *shared (cpu+cuda)* | {ct} | {ck} | - | - | - |")
        return 0

    print(f"effort instrument   (concept list: {n_items} items, closed)")
    print(f"{'backend':9s} {'LOC':>6s} {'kernel':>7s} {'concepts':>10s} "
          f"{'h(prod)':>8s} {'h(blk)':>7s}  status")
    print("-" * 70)
    for r in rows:
        if not r["present"]:
            print(f"{r['backend']:9s} {'-':>6s} {'-':>7s} {'-':>10s} "
                  f"{'-':>8s} {'-':>7s}  not implemented")
            continue
        c = "unscored" if r["concepts"] is None else f"{r['concepts']}/{n_items}"
        print(f"{r['backend']:9s} {r['loc']:6d} {r['kernel']:7d} {c:>10s} "
              f"{r['prod']:8.1f} {r['blocked']:7.1f}  ok")
    print("-" * 70)
    print(f"{'COMMON':9s} {ct:6d} {ck:7d}  shared by cpu+cuda, counted once")

    if ck > 0 or cf > 0:
        print("\nNOTE: the shared header holds the kernel for cpu and cuda, so their")
        print("      'kernel' column is ~0 by construction and COMMON carries it.")
        print("      Per spec/kernel_spec.md section 8, openacc/mpi/numba/simd must each")
        print("      be written in their own idiom, so their kernel lines are real.")

    missing = [r["backend"] for r in rows if r["present"] and r["concepts"] is None]
    if missing:
        print(f"\nUNSCORED: {', '.join(missing)} - fill spec/effort_data.csv.")
        print(f"  Requires all {n_items} items to carry a 0/1 before a count is reported.")

    nohrs = [r["backend"] for r in rows if r["present"] and r["entries"] == 0]
    if nohrs:
        print(f"\nNO HOURS LOGGED for: {', '.join(nohrs)} - fill spec/hours.csv.")
        print("  Hours cannot be reconstructed later. This is dimension C of the claim.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
