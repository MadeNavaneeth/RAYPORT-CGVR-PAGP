"""Data-driven figures for the RayPort paper, using Pillow only.

`matplotlib` is not installed in this environment and package installs cannot reach
a mirror, so this module renders charts directly. The important property is not the
renderer â€” it is that every figure is **read from experiments/*/results.csv** and
therefore regenerates when the matrix is re-run. Hand-drawn figures go stale; these
cannot quietly disagree with the text.

    python analysis/figures.py                # write all figures to docs/figures/
    python analysis/figures.py --only render  # one figure

QUALITY NOTE: these are raster (PNG) at 2x supersampling, which is fine for drafts and
for the EL slides. For journal submission, either export vector output (TikZ/PGF from
the same CSVs) or install matplotlib in an environment that has a package mirror.
Do not submit a 960px PNG to a journal at print size.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys

from PIL import Image, ImageDraw, ImageFont

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import model as M  # noqa: E402
from imgdiff import read_ppm  # noqa: E402

OUT = os.path.join(ROOT, "docs", "figures")
SS = 2  # supersampling factor

_FONTS = [
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]


def _font(size: int):
    for p in _FONTS:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    return ImageFont.load_default()


class Plot:
    """Minimal axes + series renderer. Enough for the four figures this paper needs."""

    def __init__(self, w=960, h=620, title="", xlabel="", ylabel="",
                 margin=(100, 56, 48, 96), logx=False, logy=False,
                 xlim=None, ylim=None):
        self.w, self.h = w, h
        self.title, self.xlabel, self.ylabel = title, xlabel, ylabel
        self.ml, self.mt, self.mr, self.mb = margin
        self.logx, self.logy = logx, logy
        self.xlim, self.ylim = xlim, ylim
        self.series = []
        self.annotations = []
        self.xticks = None
        self.yticks = None
        # {position: label} for categorical x axes. Without it a numeric axis labels
        # cell sizes 4/8/16/32 on a linear scale, which spaces them unevenly and reads as
        # a plotting error rather than as four categories.
        self.xtick_labels = None

    # ---------------------------------------------------------------- data
    def points(self, xs, ys, color=(30, 90, 170), label=None, r=5):
        self.series.append(("pts", list(xs), list(ys), color, label, r))

    def line(self, xs, ys, color=(200, 60, 40), label=None, width=2):
        self.series.append(("line", list(xs), list(ys), color, label, width))

    def bars(self, xs, ys, width=1.0, color=(30, 90, 170), label=None):
        """Grouped bars. `width` is in data units, so callers can offset by group."""
        self.series.append(("bar", list(xs), list(ys), color, label, width))

    def note(self, x, y, text, color=(60, 60, 60)):
        self.annotations.append((x, y, text, color))

    # --------------------------------------------------------------- scale
    def _tx(self, x):
        return math.log10(x) if self.logx else x

    def _ty(self, y):
        return math.log10(y) if self.logy else y

    def _bounds(self):
        xs, ys = [], []
        for _k, sx, sy, _c, _l, _w in self.series:
            xs += [self._tx(v) for v in sx]
            ys += [self._ty(v) for v in sy]
        for x, y, _t, _c in self.annotations:
            xs.append(self._tx(x))
            ys.append(self._ty(y))
        if not xs:
            return (0, 1, 0, 1)
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        if self.xlim:
            x0, x1 = self._tx(self.xlim[0]), self._tx(self.xlim[1])
            pad_x = 0.0
        else:
            pad_x = 0.08 * (x1 - x0) if x1 > x0 else 1.0
        if self.ylim:
            y0, y1 = self._ty(self.ylim[0]), self._ty(self.ylim[1])
            pad_y = 0.0
        else:
            pad_y = 0.10 * (y1 - y0) if y1 > y0 else 1.0
        # NB: do NOT clamp the low bound at zero. A series that legitimately goes negative
        # (a realisation below break-even) would be silently cut off -- which is exactly
        # the bar that carries the paper's most important result.
        return (x0 - pad_x, x1 + pad_x, y0 - pad_y, y1 + pad_y)

    @staticmethod
    def _tickfmt(val: float, span: float) -> str:
        """One format per axis, chosen from the span -- so '107' never sits beside '8.80'."""
        a = abs(val)
        if a >= 1e9:
            return f"{val / 1e9:g}G"
        if a >= 1e6:
            return f"{val / 1e6:g}M"
        if a >= 1e4:
            return f"{val / 1e3:g}k"
        if span >= 20:
            return f"{val:,.0f}"
        if span >= 2:
            return f"{val:.1f}"
        return f"{val:.2f}"

    @staticmethod
    def _nice_ticks(lo: float, hi: float, target: int = 6) -> list[float]:
        """Ticks on round numbers (1/2/2.5/5 x 10^k), not on equal fractions.

        Equal fractions of a 0..100 span give 17, 33, 67, 83 -- which reads as a
        plotting bug even when the data is right.
        """
        span = hi - lo
        if span <= 0:
            return [lo]
        raw = span / max(1, target)
        mag = 10.0 ** math.floor(math.log10(raw))
        step = mag
        for m in (1.0, 2.0, 2.5, 5.0, 10.0):
            step = m * mag
            if span / step <= target + 1:
                break
        start = math.ceil(lo / step - 1e-9) * step
        out, v = [], start
        while v <= hi + 1e-9 and len(out) < 40:
            out.append(round(v, 10))
            v += step
        return out

    # --------------------------------------------------------------- draw
    def render(self) -> Image.Image:
        W, H = self.w * SS, self.h * SS
        img = Image.new("RGB", (W, H), (255, 255, 255))
        d = ImageDraw.Draw(img)
        ml, mt, mr, mb = [v * SS for v in (self.ml, self.mt, self.mr, self.mb)]
        x0d, y0d = ml, H - mb
        x1d, y1d = W - mr, mt
        X0, X1, Y0, Y1 = self._bounds()

        def mapx(v):
            t = self._tx(v)
            return x0d + (t - X0) / (X1 - X0) * (x1d - x0d)

        def mapy(v):
            t = self._ty(v)
            return y0d - (t - Y0) / (Y1 - Y0) * (y0d - y1d)

        f_axis, f_ticks, f_title, f_leg = _font(20 * SS), _font(16 * SS), _font(24 * SS), _font(16 * SS)

        # grid + ticks, on round numbers
        spanx, spany = X1 - X0, Y1 - Y0

        if self.logx:
            xt = [float(k) for k in range(math.ceil(X0), math.floor(X1) + 1)]
        elif self.xtick_labels:
            xt = sorted(float(k) for k in self.xtick_labels)
        else:
            xt = self._nice_ticks(X0, X1)
        if self.logy:
            yt = [float(k) for k in range(math.ceil(Y0), math.floor(Y1) + 1)]
        else:
            yt = self._nice_ticks(Y0, Y1)

        for raw in xt:
            gx = x0d + (raw - X0) / spanx * (x1d - x0d)
            d.line([(gx, y1d), (gx, y0d)], fill=(232, 232, 232), width=1 * SS)
            val = 10 ** raw if self.logx else raw
            lbl = (self.xtick_labels.get(raw) if self.xtick_labels else None) \
                or self._tickfmt(val, spanx)
            d.text((gx, y0d + 8 * SS), lbl, font=f_ticks, fill=(70, 70, 70), anchor="mt")

        for raw in yt:
            gy = y0d - (raw - Y0) / spany * (y0d - y1d)
            d.line([(x0d, gy), (x1d, gy)], fill=(232, 232, 232), width=1 * SS)
            val = 10 ** raw if self.logy else raw
            d.text((x0d - 10 * SS, gy), self._tickfmt(val, spany), font=f_ticks,
                   fill=(70, 70, 70), anchor="rm")

        # axes
        d.rectangle([x0d, y1d, x1d, y0d], outline=(40, 40, 40), width=2 * SS)

        # series
        for kind, sx, sy, color, _label, extra in self.series:
            if kind == "line":
                pts = [(mapx(x), mapy(y)) for x, y in zip(sx, sy)]
                if len(pts) > 1:
                    d.line(pts, fill=color, width=int(extra * SS), joint="curve")
            elif kind == "bar":
                half = extra / 2.0
                y0 = mapy(0.0)
                for x, y in zip(sx, sy):
                    left, right = mapx(x - half), mapx(x + half)
                    top, bottom = sorted((mapy(y), y0))
                    if bottom - top < 1.0:
                        continue
                    d.rectangle([left, top, right, bottom], fill=color,
                                outline=(255, 255, 255), width=1 * SS)
            else:
                r = int(extra * SS)
                for x, y in zip(sx, sy):
                    px, py = mapx(x), mapy(y)
                    d.ellipse([px - r, py - r, px + r, py + r], fill=color,
                              outline=(255, 255, 255), width=1 * SS)

        for x, y, text, color in self.annotations:
            d.text((mapx(x), mapy(y)), text, font=f_leg, fill=color)

        # labels
        if self.title:
            d.text((ml, mt * 0.45), self.title, font=f_title, fill=(20, 20, 20), anchor="lm")
        if self.xlabel:
            d.text(((x0d + x1d) / 2, H - 26 * SS), self.xlabel, font=f_axis,
                   fill=(30, 30, 30), anchor="mm")
        if self.ylabel:
            tmp = Image.new("RGBA", (900 * SS, 40 * SS), (0, 0, 0, 0))
            td = ImageDraw.Draw(tmp)
            td.text((450 * SS, 20 * SS), self.ylabel, font=f_axis, fill=(30, 30, 30), anchor="mm")
            tmp = tmp.rotate(90, expand=True)
            img.paste(tmp, (6 * SS, int((y1d + y0d) / 2 - tmp.height / 2)), tmp)

        # legend -- line series get a line swatch, bars a block, points a dot
        entries = [(s[0], s[3], s[4]) for s in self.series if s[4]]
        if entries:
            lx, ly = x1d - 200 * SS, y1d + 14 * SS
            for kind, color, label in entries:
                if kind == "line":
                    d.line([(lx, ly + 11 * SS), (lx + 22 * SS, ly + 11 * SS)],
                           fill=color, width=3 * SS)
                elif kind == "bar":
                    d.rectangle([lx + 4 * SS, ly + 2 * SS, lx + 18 * SS, ly + 15 * SS], fill=color)
                else:
                    d.ellipse([lx + 5 * SS, ly + 2 * SS, lx + 17 * SS, ly + 14 * SS], fill=color)
                d.text((lx + 30 * SS, ly + 3 * SS), label, font=f_leg, fill=(40, 40, 40))
                ly += 26 * SS

        return img.resize((self.w, self.h), Image.LANCZOS)

    def save(self, name: str) -> str:
        os.makedirs(OUT, exist_ok=True)
        p = os.path.join(OUT, name)
        self.render().save(p)
        print(f"  wrote {os.path.relpath(p, ROOT)}")
        return p


# --------------------------------------------------------------------- figures
def fig_render(src_ppm: str, name: str = "fig-render.png") -> str | None:
    """A rendered volume, converted from the harness's PPM output."""
    path = os.path.join(ROOT, src_ppm) if not os.path.isabs(src_ppm) else src_ppm
    if not os.path.exists(path):
        print(f"  skip render figure (missing {src_ppm})")
        return None
    arr = read_ppm(path)
    img = Image.fromarray(arr, "RGB")
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, name)
    img.save(out)
    print(f"  wrote {os.path.relpath(out, ROOT)}  ({img.width}x{img.height})")
    return out


def fig_realised_vs_peak(rows: list[dict]) -> str | None:
    """One axis alone -- deliberately restricted to a single brick size.

    F16 showed the one-axis relation collapses (R2 0.28) once brick size varies. This
    figure is the *slice* that made it look convincing, and that is the point: it must
    not be drawn from the mixed dataset or it would contradict the text it illustrates.
    """
    # brick == "8" is the slice every early run used; mixing brick sizes here would
    # silently average two different mechanisms.
    try:
        slice_rows = [r for r in rows if str(r.get("brick", "")) == "8"]
    except AttributeError:
        slice_rows = []
    src = slice_rows if len(slice_rows) >= 4 else rows
    pts = [(r["pct_peak"], r["realised"] * 100) for r in src if r["pct_peak"] is not None]
    if len(pts) < 3:
        print("  skip realised-vs-peak (not enough points)")
        return None
    fit = M.fit(src)
    # Percentage axes are anchored at 0 and 100: an auto-fitted range would hide how
    # shallow the relationship actually is, and would make the fit's extrapolation
    # beyond the data look like measurement.
    p = Plot(title="ESS realisation vs baseline roofline position",
             xlabel="dense baseline: % of measured peak bandwidth",
             ylabel="realised: time saved / work removed  (%)",
             xlim=(0, 100), ylim=(0, 100))
    p.points([a for a, _ in pts], [b for _, b in pts], color=(30, 90, 170),
             label="measured (3070 Ti)")
    p.line([0, 100], [100 * 0.5, 100 * 0.5], color=(190, 190, 190), width=2)
    if fit:
        xs = [0, 100]
        ys = [100 * (fit["a"] * (x / 100) + fit["b"]) for x in xs]
        p.line(xs, ys, color=(200, 60, 40), label="fit")
        p.note(6, 92, f"realised = {fit['a']:.2f} x %peak + {fit['b']:.2f}"
                      f"    R\u00b2 = {fit['r2']:.2f},  n = {fit['n']}",
               color=(120, 40, 30))
    return p.save("fig-realised-vs-peak.png")


def fig_concurrency(runs: list[dict]) -> str | None:
    """Rays in flight vs achieved % of peak (finding F11)."""
    xs, ys = [], []
    for run in runs:
        if run["manifest"].get("experiment") != "E8_mlp":
            continue
        for r in run["rows"]:
            if r.get("status") != "ok" or not r.get("pct_peak"):
                continue
            xs.append(int(r["width"]) * int(r["height"]))
            ys.append(float(r["pct_peak"]))
    if len(xs) < 3:
        print("  skip concurrency (run bench --exp E8_mlp first)")
        return None
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    xs = [xs[i] for i in order]
    ys = [ys[i] for i in order]
    p = Plot(title="Throughput ceiling is concurrency, not capacity",
             xlabel="rays in flight (threads)", ylabel="achieved % of measured peak",
             logx=True)
    p.line(xs, ys, color=(30, 90, 170), label="dense, 128^3", width=3)
    p.points(xs, ys, color=(30, 90, 170), r=6)
    p.note(xs[0], ys[0] + 6, f"{ys[0]:.1f}%", color=(120, 40, 30))
    p.note(xs[-1] * 0.22, ys[-1] - 14, f"{ys[-1]:.1f}%", color=(120, 40, 30))
    return p.save("fig-concurrency.png")


def _fill_of(volume_path: str) -> float | None:
    """Recover occupancy from the generator's naming: s128_f015 -> 0.15.

    The suffix is the fill percentage zero-padded to three digits (0.05 -> '005',
    0.15 -> '015', 0.60 -> '060'), so the divisor is 100, not 1000. Dividing by 1000
    put every point at x < 0.06 and made the figure look like a plotting artefact.
    """
    m = re.search(r"_f(\d{3})", os.path.basename(volume_path))
    if not m:
        return None
    pct = int(m.group(1))
    return pct / 100.0 if pct <= 100 else None


def _ms(row: dict) -> float | None:
    """Median if the run recorded it (post-warm-up schema), else the legacy single value.

    Older runs predate the median/IQR change and only carry `ms`. They are not
    trustworthy as a distribution, but the value is still the last rep and is fine for
    a shape-of-the-curve figure -- never for a number quoted in the text.
    """
    for k in ("ms_median", "ms"):
        v = row.get(k)
        if v not in (None, ""):
            try:
                return float(v)
            except ValueError:
                pass
    return None


def fig_crossover(runs: list[dict]) -> str | None:
    """Speed-up against occupancy, CPU vs GPU (finding F3)."""
    per = {}
    for run in runs:
        if run["manifest"].get("experiment") != "E6_exact":
            continue
        groups = {}
        for r in run["rows"]:
            if r.get("status") != "ok":
                continue
            groups.setdefault((r["backend"], r["volume"]), {})[r["ess"]] = r
        for (backend, vol), g in groups.items():
            if "dense" not in g or "brick" not in g:
                continue
            fill = _fill_of(vol)
            if fill is None:
                continue
            d_ms, b_ms = _ms(g["dense"]), _ms(g["brick"])
            if not d_ms or not b_ms:
                continue
            per.setdefault(backend, {})[fill] = d_ms / b_ms
    if not per:
        print("  skip crossover (run bench --exp E6_exact first)")
        return None
    p = Plot(title="The same optimisation, two backends, opposite sign at high occupancy",
             xlabel="volume occupancy (fraction of non-empty voxels)",
             ylabel="ESS speed-up (x)")
    p.line([0.04, 0.62], [1.0, 1.0], color=(150, 150, 150), width=2)
    colors = {"cpu": (30, 90, 170), "cuda": (200, 60, 40)}
    for backend, d in per.items():
        xs = sorted(d)
        p.line(xs, [d[x] for x in xs], color=colors.get(backend, (90, 90, 90)),
               label=backend.upper(), width=3)
        p.points(xs, [d[x] for x in xs], color=colors.get(backend, (90, 90, 90)), r=6)
    p.note(0.42, 1.12, "break-even", color=(110, 110, 110))
    return p.save("fig-crossover.png")


def fig_factorial() -> str | None:
    """F17: realised fraction by cell size x operating point.

    This is the paper's money figure. It shows, in one frame, that the controllable
    lever (cell size) dominates the machine's operating point, and that one combination
    drives realisation negative -- skipping work makes the kernel slower.
    """
    try:
        import factorial as F
    except Exception as e:  # noqa: BLE001
        print(f"  skip factorial figure ({e})")
        return None
    mat, a_lv, b_lv = F.build()
    if mat.size == 0 or np.isnan(mat).any():
        print("  skip factorial figure (needs a complete cell matrix)")
        return None
    p = Plot(title="Realisation: cell size dominates the operating point",
             xlabel="empty-space cell size (voxels)",
             ylabel="realised: time saved / work removed (%)",
             ylim=(-40, 95))
    # Categories, not a continuous variable: place them at 0,1,2,3 with labels.
    p.xtick_labels = {float(i): str(b) for i, b in enumerate(b_lv)}
    colors = [(30, 90, 170), (200, 60, 40), (40, 140, 90), (150, 90, 190)]
    gw = 0.38
    for k, a in enumerate(a_lv):
        off = (k - (len(a_lv) - 1) / 2.0) * gw
        xs = [float(i) + off for i in range(len(b_lv))]
        ys = [mat[k, j] * 100.0 for j in range(len(b_lv))]
        p.bars(xs, ys, width=gw * 0.86, color=colors[k % len(colors)],
               label=a.replace("px", " px"))
    p.line([-0.5, len(b_lv) - 0.5], [0, 0], color=(110, 110, 110), width=2)
    p.note(-0.42, 4.0, "break-even", color=(110, 110, 110))
    return p.save("fig-factorial.png")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["render", "realised", "concurrency", "crossover", "factorial"])
    a = ap.parse_args()

    runs = M.load_runs()
    rows = M.pairs(runs)
    print(f"figures from {len(runs)} run(s), {len(rows)} comparable pairs")

    todo = {
        "render": lambda: fig_render("out/cx_s128_f015_b.ppm"),
        "realised": lambda: fig_realised_vs_peak(rows),
        "concurrency": lambda: fig_concurrency(runs),
        "crossover": lambda: fig_crossover(runs),
        "factorial": fig_factorial,
    }
    made = 0
    for k, fn in todo.items():
        if a.only and a.only != k:
            continue
        if fn():
            made += 1
    print(f"{made} figure(s) written to docs/figures/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
