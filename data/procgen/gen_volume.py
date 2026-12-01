"""Generate synthetic volumes for RayPort.

Why procedural: the paper's key independent variable is *fill ratio* (how much of
the volume is non-empty), because that is what empty-space skipping exploits. A
procedural SDF lets us dial fill ratio exactly and reproduce a scene from a seed,
which a downloaded CT cannot. One real CT volume is still used for the realism
figure -- see spec/kernel_spec.md.

Usage:
    python gen_volume.py --n 128 --kind spheres --fill 0.15 --seed 1 --out big.vol

File format (must match kernels/common/volume.hpp):
    magic b"RAYPVOL1" | int32 n (little endian) | n^3 uint8
"""

from __future__ import annotations

import argparse
import struct

import numpy as np


def _grid(n: int):
    """Voxel-centre coordinates in [0,1]^3, shape (n, n, n)."""
    axis = (np.arange(n, dtype=np.float32) + 0.5) / n
    return np.meshgrid(axis, axis, axis, indexing="ij")


def _sdf_spheres(n: int, rng: np.random.Generator, count: int = 7):
    """Union of spheres -- the classic 'does ESS work at all' scene."""
    x, y, z = _grid(n)
    d = np.full((n, n, n), 1e9, dtype=np.float32)
    for _ in range(count):
        c = rng.uniform(0.2, 0.8, size=3).astype(np.float32)
        r = rng.uniform(0.06, 0.20)
        di = np.sqrt((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) - r
        d = np.minimum(d, di)
    return d


def _sdf_torus(n: int, rng: np.random.Generator):
    x, y, z = _grid(n)
    big, small = 0.30, 0.11
    q = np.sqrt((x - 0.5) ** 2 + (z - 0.5) ** 2) - big
    return np.sqrt(q * q + (y - 0.5) ** 2) - small


def _sdf_lattice(n: int, rng: np.random.Generator, period: float = 0.22, rad: float = 0.055):
    """Regular structure -- deliberately *bad* for ESS, so ESS's worst case is covered."""
    x, y, z = _grid(n)
    px = np.abs(((x / period) % 1.0) - 0.5) * period
    py = np.abs(((y / period) % 1.0) - 0.5) * period
    pz = np.abs(((z / period) % 1.0) - 0.5) * period
    return np.sqrt(px * px + py * py + pz * pz) - rad


KINDS = {"spheres": _sdf_spheres, "torus": _sdf_torus, "lattice": _sdf_lattice}


def build(n: int, kind: str, fill: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    d = KINDS[kind](n, rng)

    # A *signed band* around the surface, not a solid interior. Fill ratio is the
    # paper's main independent variable (it is exactly what ESS exploits), so the
    # geometry has to be able to reach any requested value: thickening the band
    # outward raises fill, thinning it lowers fill.
    band = np.clip((0.10 - d) / 0.20, 0.0, 1.0) ** 0.7
    q = np.round(band * 255.0).astype(np.int32)
    if 0.0 < fill < 1.0:
        thr = int(np.quantile(q, 1.0 - fill))
        mask = q > thr
        q[~mask] = 0
        if mask.any():                      # stretch survivors over 1..255
            lo, hi = int(q[mask].min()), int(q[mask].max())
            if hi > lo:
                q[mask] = 1 + (q[mask] - lo) * 254 // (hi - lo)
        if mask.mean() < fill * 0.9:
            print(f"  WARNING: requested fill {fill:.3f} is not reachable with this "
                  f"geometry; got {mask.mean():.3f}")
    else:
        q[:] = 0
    return q.astype(np.uint8)


def write_vol(path: str, vol: np.ndarray) -> None:
    n = vol.shape[0]
    assert vol.shape == (n, n, n), f"expected cubic volume, got {vol.shape}"
    with open(path, "wb") as f:
        f.write(b"RAYPVOL1")
        f.write(struct.pack("<i", n))
        f.write(vol.tobytes(order="C"))   # z-major: index = (z*n + y)*n + x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--kind", choices=sorted(KINDS), default="spheres")
    ap.add_argument("--fill", type=float, default=0.15,
                    help="target non-empty fraction (0..1); 0 or 1 for the extremes")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    vol = build(a.n, a.kind, a.fill, a.seed)
    write_vol(a.out, vol)
    nz = float((vol > 0).mean())
    print(f"{a.out}: n={a.n} kind={a.kind} fill_requested={a.fill:.3f} fill_actual={nz:.3f}")


if __name__ == "__main__":
    main()
