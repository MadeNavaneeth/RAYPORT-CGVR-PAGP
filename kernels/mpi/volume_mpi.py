"""RayPort MPI rung — image-space decomposition across ranks.

Each rank renders a contiguous block of image rows; results are gathered to
rank 0 and written as a PPM. Uses the same scalar DVR kernel as the CPU
reference, so the output matches the CPU image within floating-point tolerance.

Run (4 ranks):
    mpiexec -n 4 python kernels/mpi/volume_mpi.py --volume data/vol/s128_f015.vol \\
        --out out/mpi.ppm --width 256 --height 256 --samples 256
"""
import argparse
import json
import os
import struct
import sys

import numpy as np
from mpi4py import MPI

KTF = 256


def load_volume(path):
    with open(path, "rb") as f:
        magic = f.read(8)
        assert magic == b"RAYPVOL1", "bad magic"
        n = struct.unpack("<i", f.read(4))[0]
        data = np.frombuffer(f.read(n * n * n), dtype=np.uint8).reshape((n, n, n)).copy()
    return n, data


def make_tf():
    tf = np.zeros(KTF * 4, dtype=np.float32)
    for i in range(KTF):
        v = np.float32(i) / np.float32(KTF - 1)
        tf[i * 4 + 0] = v; tf[i * 4 + 1] = v; tf[i * 4 + 2] = v; tf[i * 4 + 3] = v * v
    return tf


def camera_ray(cam_pos, cam_target, cam_up, fov, width, height, px, py):
    fwd = cam_target - cam_pos
    fl = np.linalg.norm(fwd)
    f = fwd / fl
    r = np.cross(f, cam_up)
    r = r / np.linalg.norm(r)
    u = np.cross(r, f)
    tanHalf = np.tan(fov * 0.5 * np.pi / 180.0)
    aspect = width / height
    ndcX = (2.0 * (px + 0.5) / width - 1.0) * aspect * tanHalf
    ndcY = (1.0 - 2.0 * (py + 0.5) / height) * tanHalf
    d = f + r * ndcX + u * ndcY
    d = d / np.linalg.norm(d)
    return cam_pos.copy(), d


def shade_pixel(vol, tf, n, cam_pos, cam_target, cam_up, fov, width, height,
                samples, px, py):
    ox, oy, oz = cam_pos
    dx, dy, dz = camera_ray(cam_pos, cam_target, cam_up, fov, width, height, px, py)[1]
    # intersect box [0,1]^3
    tmin, tmax = -1e30, 1e30
    for o, d, lo, hi in ((ox, dx, 0.0, 1.0), (oy, dy, 0.0, 1.0), (oz, dz, 0.0, 1.0)):
        if abs(d) < 1e-12:
            if o < lo or o > hi:
                return 0.0, 0.0, 0.0, 0
        else:
            ta = (lo - o) / d; tb = (hi - o) / d
            if ta > tb: ta, tb = tb, ta
            if ta > tmin: tmin = ta
            if tb < tmax: tmax = tb
    if tmin > tmax:
        return 0.0, 0.0, 0.0, 0
    if tmin < 0: tmin = 0.0
    t0b, t1b = tmin, tmax
    dt = 1.0 / samples
    accR = accG = accB = 0.0; T = 1.0
    t = t0b; steps = 0; lookups = 0
    invN = 1.0 / n
    while t < t1b and T > 1e-3 and steps < 8192:
        pxw = ox + dx * t; pyw = oy + dy * t; pzw = oz + dz * t
        # sampleVolume trilinear
        fx = pxw * n - 0.5; fy = pyw * n - 0.5; fz = pzw * n - 0.5
        x0 = int(np.floor(fx)); y0 = int(np.floor(fy)); z0 = int(np.floor(fz))
        tx = fx - x0; ty = fy - y0; tz = fz - z0
        def clamp(v):
            if v < 0: return 0
            if v > n - 1: return n - 1
            return v
        def vox(x, y, z):
            return float(vol[clamp(z), clamp(y), clamp(x)])  # vol is (n,n,n) numpy
        c00 = (1-tx)*vox(x0,y0,z0) + tx*vox(x0+1,y0,z0)
        c10 = (1-tx)*vox(x0,y0+1,z0) + tx*vox(x0+1,y0+1,z0)
        c01 = (1-tx)*vox(x0,y0,z0+1) + tx*vox(x0+1,y0,z0+1)
        c11 = (1-tx)*vox(x0,y0+1,z0+1) + tx*vox(x0+1,y0+1,z0+1)
        v = (1-tz)*((1-ty)*c00 + ty*c10) + tz*((1-ty)*c01 + ty*c11)
        lookups += 1
        ti = int(v * (KTF - 1) + 0.5)
        if ti < 0: ti = 0
        if ti > KTF - 1: ti = KTF - 1
        a = float(tf[ti * 4 + 3])
        if a > 0.0:
            accR += T * a * float(tf[ti * 4 + 0])
            accG += T * a * float(tf[ti * 4 + 1])
            accB += T * a * float(tf[ti * 4 + 2])
            T *= (1.0 - a)
        t += dt
        steps += 1
    r = accR if accR < 1.0 else 1.0
    g = accG if accG < 1.0 else 1.0
    b = accB if accB < 1.0 else 1.0
    return r, g, b, lookups


def write_ppm(path, rgb, w, h):
    with open(path, "wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode())
        arr = (np.clip(rgb.reshape(h, w, 3) * 255 + 0.5, 0, 255).astype(np.uint8)).reshape(-1, 3)
        f.write(arr.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", required=True)
    ap.add_argument("--out", default="mpi.ppm")
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--reps", type=int, default=1)
    args = ap.parse_args()
    if min(args.width, args.height, args.samples, args.reps) < 1 or args.warmup < 0:
        ap.error("dimensions, samples and reps must be positive; warmup must be non-negative")

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # Load volume on rank 0, broadcast
    if rank == 0:
        n, data = load_volume(args.volume)
    else:
        n, data = None, None
    n = comm.bcast(n, root=0)
    if rank != 0:
        data = np.empty((n, n, n), dtype=np.uint8)
    comm.Bcast(data, root=0)

    tf = make_tf()
    import math
    yaw, pitch, dist = 0.0, 20.0, 3.0
    cy = math.cos(pitch * math.pi / 180.0)
    sy = math.sin(pitch * math.pi / 180.0)
    yr = yaw * math.pi / 180.0
    cam_pos = np.array([0.5 + math.sin(yr) * cy * dist,
                        0.5 + sy * dist,
                        0.5 + math.cos(yr) * cy * dist], dtype=np.float64)
    cam_target = np.array([0.5, 0.5, 0.5])
    cam_up = np.array([0.0, 1.0, 0.0])
    fov = 45.0

    # Decompose rows
    rows_per = args.height // size
    rem = args.height % size
    if rank < rem:
        my_rows = rows_per + 1
        start_row = rank * (rows_per + 1)
    else:
        my_rows = rows_per
        start_row = rem * (rows_per + 1) + (rank - rem) * rows_per

    local_rgb = np.zeros((my_rows, args.width, 3), dtype=np.float32)
    full_rgb = np.empty((args.height, args.width, 3), dtype=np.float32) if rank == 0 else None
    counts = [(rows_per + (1 if r < rem else 0)) * args.width * 3 for r in range(size)]
    displacements = [sum(counts[:r]) for r in range(size)]
    ms_all, compute_ms_all = [], []
    lk_total = 0
    for rep in range(-args.warmup, args.reps):
        comm.Barrier()
        start = MPI.Wtime()
        local_lookups = 0
        for j in range(my_rows):
            gy = start_row + j
            for px in range(args.width):
                r, g, b, lk = shade_pixel(data, tf, n, cam_pos, cam_target, cam_up, fov,
                                          args.width, args.height, args.samples, px, gy)
                local_rgb[j, px, 0] = r
                local_rgb[j, px, 1] = g
                local_rgb[j, px, 2] = b
                local_lookups += lk
        finished_compute = MPI.Wtime()
        comm.Gatherv(local_rgb, [full_rgb, counts, displacements, MPI.FLOAT] if rank == 0 else None, root=0)
        lk_total = comm.reduce(local_lookups, op=MPI.SUM, root=0)
        finished = MPI.Wtime()
        max_compute = comm.reduce((finished_compute - start) * 1000, op=MPI.MAX, root=0)
        max_total = comm.reduce((finished - start) * 1000, op=MPI.MAX, root=0)
        if rank == 0 and rep >= 0:
            compute_ms_all.append(max_compute)
            ms_all.append(max_total)

    if rank == 0:
        write_ppm(args.out, full_rgb, args.width, args.height)
        print(json.dumps({"backend": "mpi", "ess": "dense", "n": n,
                          "width": args.width, "height": args.height, "samples": args.samples,
                          "ranks": size, "warmup": args.warmup, "reps": args.reps,
                          "timing_scope": "max rank time: render + gather + lookup reduction",
                          "ms": float(np.median(ms_all)), "ms_all": ms_all,
                          "compute_ms_all": compute_ms_all, "lookups": int(lk_total), "out": args.out}))


if __name__ == "__main__":
    main()
