"""RayPort Numba CUDA rung (dense + brick ESS).

Like-for-like port of the shared DVR kernel. Run:
    python kernels/numba/volume_numba.py --volume data/vol/s128_f015.vol \\
        --out out/numba.ppm --ess dense --width 256 --height 256 --samples 256
"""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np
import math
from numba import cuda

KTF = 256


def load_volume(path):
    with open(path, "rb") as f:
        magic = f.read(8)
        assert magic == b"RAYPVOL1", "bad magic"
        n = struct.unpack("<i", f.read(4))[0]
        data = np.frombuffer(f.read(n * n * n), dtype=np.uint8).reshape((n, n, n)).copy()
    return n, data


def build_bricks(data, brick, dilate):
    n = data.shape[0]
    nb = (n + brick - 1) // brick
    brickMax = np.zeros((nb, nb, nb), dtype=np.uint8)
    d = dilate if dilate > 0 else 0
    for bz in range(nb):
        for by in range(nb):
            for bx in range(nb):
                z0 = max(0, bz * brick - d); y0 = max(0, by * brick - d); x0 = max(0, bx * brick - d)
                z1 = min(n, (bz + 1) * brick + d); y1 = min(n, (by + 1) * brick + d); x1 = min(n, (bx + 1) * brick + d)
                brickMax[bz, by, bx] = int(data[z0:z1, y0:y1, x0:x1].max()) if data.size else 0
    return brickMax, nb


def make_tf():
    tf = np.zeros(KTF * 4, dtype=np.float32)
    for i in range(KTF):
        v = np.float32(i) / np.float32(KTF - 1)
        tf[i * 4 + 0] = v
        tf[i * 4 + 1] = v
        tf[i * 4 + 2] = v
        tf[i * 4 + 3] = v * v
    return tf


@cuda.jit
def shade_kernel(out_rgb, lookups_arr, vol, brickMax, tf, n, brick, nb, brickW,
                 cam_pos_x, cam_pos_y, cam_pos_z,
                 cam_tgt_x, cam_tgt_y, cam_tgt_z,
                 cam_up_x, cam_up_y, cam_up_z,
                 fov, width, height, samples, dt, ess_mode, maxSteps):
    px = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    py = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
    if px >= width or py >= height:
        return

    # camera ray
    fwd_x = cam_tgt_x - cam_pos_x
    fwd_y = cam_tgt_y - cam_pos_y
    fwd_z = cam_tgt_z - cam_pos_z
    fl = math.sqrt(fwd_x * fwd_x + fwd_y * fwd_y + fwd_z * fwd_z)
    f_x = fwd_x / fl; f_y = fwd_y / fl; f_z = fwd_z / fl
    r_x = f_y * cam_up_z - f_z * cam_up_y
    r_y = f_z * cam_up_x - f_x * cam_up_z
    r_z = f_x * cam_up_y - f_y * cam_up_x
    rl = math.sqrt(r_x * r_x + r_y * r_y + r_z * r_z)
    r_x /= rl; r_y /= rl; r_z /= rl
    u_x = r_y * f_z - r_z * f_y
    u_y = r_z * f_x - r_x * f_z
    u_z = r_x * f_y - r_y * f_x
    tanHalf = math.tan(np.float32(fov) * np.float32(0.5) * np.float32(3.14159265358979) / np.float32(180.0))
    aspect = np.float32(width) / np.float32(height)
    ndcX = (np.float32(2.0) * (np.float32(px) + np.float32(0.5)) / np.float32(width) - np.float32(1.0)) * aspect * tanHalf
    ndcY = (np.float32(1.0) - np.float32(2.0) * (np.float32(py) + np.float32(0.5)) / np.float32(height)) * tanHalf
    dir_x = f_x + r_x * ndcX + u_x * ndcY
    dir_y = f_y + r_y * ndcX + u_y * ndcY
    dir_z = f_z + r_z * ndcX + u_z * ndcY
    dl = math.sqrt(dir_x * dir_x + dir_y * dir_y + dir_z * dir_z)
    dir_x /= dl; dir_y /= dl; dir_z /= dl
    ox = cam_pos_x; oy = cam_pos_y; oz = cam_pos_z
    dx = dir_x; dy = dir_y; dz = dir_z

    # intersect box [0,1]^3 via slab
    tmin = np.float32(-1e30); tmax = np.float32(1e30)
    # x
    if abs(dx) < 1e-12:
        if not (ox >= 0.0 and ox <= 1.0):
            out_rgb[(py * width + px) * 3 + 0] = 0.0
            out_rgb[(py * width + px) * 3 + 1] = 0.0
            out_rgb[(py * width + px) * 3 + 2] = 0.0
            lookups_arr[py * width + px] = 0
            return
    else:
        ta = (np.float32(0.0) - ox) / dx; tb = (np.float32(1.0) - ox) / dx
        if ta > tb: ta, tb = tb, ta
        if ta > tmin: tmin = ta
        if tb < tmax: tmax = tb
    if tmin > tmax:
        out_rgb[(py * width + px) * 3 + 0] = 0.0
        out_rgb[(py * width + px) * 3 + 1] = 0.0
        out_rgb[(py * width + px) * 3 + 2] = 0.0
        lookups_arr[py * width + px] = 0
        return
    # y
    if abs(dy) < 1e-12:
        if not (oy >= 0.0 and oy <= 1.0):
            out_rgb[(py * width + px) * 3 + 0] = 0.0
            out_rgb[(py * width + px) * 3 + 1] = 0.0
            out_rgb[(py * width + px) * 3 + 2] = 0.0
            lookups_arr[py * width + px] = 0
            return
    else:
        ta = (np.float32(0.0) - oy) / dy; tb = (np.float32(1.0) - oy) / dy
        if ta > tb: ta, tb = tb, ta
        if ta > tmin: tmin = ta
        if tb < tmax: tmax = tb
    if tmin > tmax:
        out_rgb[(py * width + px) * 3 + 0] = 0.0
        out_rgb[(py * width + px) * 3 + 1] = 0.0
        out_rgb[(py * width + px) * 3 + 2] = 0.0
        lookups_arr[py * width + px] = 0
        return
    # z
    if abs(dz) < 1e-12:
        if not (oz >= 0.0 and oz <= 1.0):
            out_rgb[(py * width + px) * 3 + 0] = 0.0
            out_rgb[(py * width + px) * 3 + 1] = 0.0
            out_rgb[(py * width + px) * 3 + 2] = 0.0
            lookups_arr[py * width + px] = 0
            return
    else:
        ta = (np.float32(0.0) - oz) / dz; tb = (np.float32(1.0) - oz) / dz
        if ta > tb: ta, tb = tb, ta
        if ta > tmin: tmin = ta
        if tb < tmax: tmax = tb
    if tmin > tmax:
        out_rgb[(py * width + px) * 3 + 0] = 0.0
        out_rgb[(py * width + px) * 3 + 1] = 0.0
        out_rgb[(py * width + px) * 3 + 2] = 0.0
        lookups_arr[py * width + px] = 0
        return
    t0b = tmin
    t1b = tmax
    if t0b < 0.0:
        t0b = np.float32(0.0)

    invN = np.float32(1.0) / np.float32(n)
    accR = np.float32(0.0); accG = np.float32(0.0); accB = np.float32(0.0); T = np.float32(1.0)
    t = t0b
    steps = 0
    lookups = 0
    while t < t1b and T > 1e-3 and steps < maxSteps:
        pxw = ox + dx * t
        pyw = oy + dy * t
        pzw = oz + dz * t
        if ess_mode == 1 and brickMax is not None:
            bx = int(pxw * np.float32(n)) // brick
            by = int(pyw * np.float32(n)) // brick
            bz = int(pzw * np.float32(n)) // brick
            if bx < 0: bx = 0
            if by < 0: by = 0
            if bz < 0: bz = 0
            if bx >= nb: bx = nb - 1
            if by >= nb: by = nb - 1
            if bz >= nb: bz = nb - 1
            if brickMax[bz * nb * nb + by * nb + bx] == 0:
                lx = np.float32(bx) * brickW; ly = np.float32(by) * brickW; lz = np.float32(bz) * brickW
                hx = lx + brickW; hy = ly + brickW; hz = lz + brickW
                # intersect box
                tmina = np.float32(-1e30); tmaxa = np.float32(1e30)
                if abs(dx) < 1e-12:
                    if not (ox >= lx and ox <= hx):
                        tmina = np.float32(1e30); tmaxa = np.float32(-1e30)
                else:
                    ta = (lx - ox) / dx; tb = (hx - ox) / dx
                    if ta > tb: ta, tb = tb, ta
                    if ta > tmina: tmina = ta
                    if tb < tmaxa: tmaxa = tb
                if tmina <= tmaxa:
                    if abs(dy) < 1e-12:
                        if not (oy >= ly and oy <= hy):
                            tmina = np.float32(1e30); tmaxa = np.float32(-1e30)
                    else:
                        ta = (ly - oy) / dy; tb = (hy - oy) / dy
                        if ta > tb: ta, tb = tb, ta
                        if ta > tmina: tmina = ta
                        if tb < tmaxa: tmaxa = tb
                if tmina <= tmaxa:
                    if abs(dz) < 1e-12:
                        if not (oz >= lz and oz <= hz):
                            tmina = np.float32(1e30); tmaxa = np.float32(-1e30)
                    else:
                        ta = (lz - oz) / dz; tb = (hz - oz) / dz
                        if ta > tb: ta, tb = tb, ta
                        if ta > tmina: tmina = ta
                        if tb < tmaxa: tmaxa = tb
                if tmina <= tmaxa and tmina != np.float32(1e30):
                    a0 = tmina; a1 = tmaxa
                    rel = (a1 - t0b) / dt
                    k = int(math.floor(rel)) + 1
                    if k < 1:
                        k = 1
                    nt = t0b + np.float32(k) * dt
                    if nt <= t:
                        nt = t + dt
                    t = nt
                    steps += 1
                    continue
        # sample
        # voxelAt with clamp
        fx = pxw * np.float32(n) - np.float32(0.5)
        fy = pyw * np.float32(n) - np.float32(0.5)
        fz = pzw * np.float32(n) - np.float32(0.5)
        x0i = int(math.floor(fx)); y0i = int(math.floor(fy)); z0i = int(math.floor(fz))
        tx = fx - np.float32(x0i); ty = fy - np.float32(y0i); tz = fz - np.float32(z0i)

        def clampi(v):
            if v < 0: return 0
            if v > n - 1: return n - 1
            return v

        def vox(x, y, z):
            xx = clampi(x); yy = clampi(y); zz = clampi(z)
            return np.float32(vol[zz * n * n + yy * n + xx])

        c00a = vox(x0i, y0i, z0i); c00 = c00a + (vox(x0i + 1, y0i, z0i) - c00a) * tx
        c10a = vox(x0i, y0i + 1, z0i); c10 = c10a + (vox(x0i + 1, y0i + 1, z0i) - c10a) * tx
        c01a = vox(x0i, y0i, z0i + 1); c01 = c01a + (vox(x0i + 1, y0i, z0i + 1) - c01a) * tx
        c11a = vox(x0i, y0i + 1, z0i + 1); c11 = c11a + (vox(x0i + 1, y0i + 1, z0i + 1) - c11a) * tx
        c0 = c00 + (c10 - c00) * ty; c1 = c01 + (c11 - c01) * ty
        v = c0 + (c1 - c0) * tz
        lookups += 1
        ti = int(v * np.float32(KTF - 1) + np.float32(0.5))
        if ti < 0: ti = 0
        if ti > KTF - 1: ti = KTF - 1
        a = tf[ti * 4 + 3]
        if a > 0.0:
            accR += T * a * tf[ti * 4 + 0]
            accG += T * a * tf[ti * 4 + 1]
            accB += T * a * tf[ti * 4 + 2]
            T *= (np.float32(1.0) - a)
        t += dt
        steps += 1

    idx = (py * width + px) * 3
    out_rgb[idx + 0] = accR if accR < 1.0 else 1.0
    out_rgb[idx + 1] = accG if accG < 1.0 else 1.0
    out_rgb[idx + 2] = accB if accB < 1.0 else 1.0
    lookups_arr[py * width + px] = lookups


def write_ppm(path, rgb, w, h):
    with open(path, "wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode())
        arr = (np.clip(rgb.reshape(h, w, 3) * 255 + 0.5, 0, 255).astype(np.uint8)).reshape(-1, 3)
        f.write(arr.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", required=True)
    ap.add_argument("--out", default="numba.ppm")
    ap.add_argument("--ess", default="dense", choices=["dense", "brick"])
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--brick", type=int, default=8)
    ap.add_argument("--dilate", "--brick-dilate", dest="dilate", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--reps", type=int, default=1)
    args = ap.parse_args()
    if min(args.width, args.height, args.samples, args.brick, args.reps) < 1 or args.warmup < 0:
        ap.error("dimensions, samples, brick and reps must be positive; warmup must be non-negative")

    n, data = load_volume(args.volume)
    data = np.ascontiguousarray(data, dtype=np.uint8).reshape(-1)
    vol_dev = cuda.to_device(data)
    tf_host = make_tf()
    tf_dev = cuda.to_device(tf_host)

    brickMax = None
    nb = 0
    brickW = 0.0
    if args.ess == "brick":
        bm, nb = build_bricks(data.reshape(n, n, n), args.brick, args.dilate if args.dilate > 0 else 1)
        brickMax = np.ascontiguousarray(bm.reshape(-1), dtype=np.uint8)
        brickMax_dev = cuda.to_device(brickMax)
        brickW = np.float32(args.brick) / np.float32(n)
    else:
        brickMax_dev = cuda.to_device(np.zeros(1, dtype=np.uint8))
        nb = 0
        brickW = np.float32(0.0)

    yaw = 0.0; pitch = 20.0; dist = 3.0
    cy = math.cos(pitch * math.pi / 180.0)
    sy = math.sin(pitch * math.pi / 180.0)
    yr = yaw * math.pi / 180.0
    cam_pos = np.array([0.5 + math.sin(yr) * cy * dist,
                        0.5 + sy * dist,
                        0.5 + math.cos(yr) * cy * dist], dtype=np.float32)
    cam_target = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    cam_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    fov = np.float32(45.0)
    dt = np.float32(1.0) / np.float32(args.samples)
    ess_mode = 1 if args.ess == "brick" else 0

    out_rgb = np.zeros(args.height * args.width * 3, dtype=np.float32)
    lookups = np.zeros(args.height * args.width, dtype=np.int32)

    out_dev = cuda.to_device(out_rgb)
    lookups_dev = cuda.to_device(lookups)

    threads = (16, 16)
    blocks = ((args.width + 15) // 16, (args.height + 15) // 16)

    def launch():
        shade_kernel[blocks, threads](
            out_dev, lookups_dev, vol_dev, brickMax_dev, tf_dev, n, args.brick, nb, brickW,
            np.float32(cam_pos[0]), np.float32(cam_pos[1]), np.float32(cam_pos[2]),
            np.float32(cam_target[0]), np.float32(cam_target[1]), np.float32(cam_target[2]),
            np.float32(cam_up[0]), np.float32(cam_up[1]), np.float32(cam_up[2]),
            fov, args.width, args.height, args.samples, dt,
            ess_mode, 8192,
        )

    # Compile the specialization and perform its first launch before event timing.
    first_start = time.perf_counter()
    launch()
    cuda.synchronize()
    first_launch_ms = (time.perf_counter() - first_start) * 1000
    for _ in range(args.warmup):
        launch()
    cuda.synchronize()
    ms_all = []
    for _ in range(args.reps):
        start, stop = cuda.event(timing=True), cuda.event(timing=True)
        start.record()
        launch()
        stop.record()
        stop.synchronize()
        ms_all.append(float(cuda.event_elapsed_time(start, stop)))

    out_host = out_dev.copy_to_host()
    lookups_host = lookups_dev.copy_to_host()
    write_ppm(args.out, out_host, args.width, args.height)
    print(json.dumps({"backend": "numba", "ess": args.ess, "n": n,
                      "width": args.width, "height": args.height, "samples": args.samples,
                      "brick": args.brick, "dilate": (args.dilate if args.dilate > 0 else 1) if args.ess == "brick" else 0,
                      "warmup": args.warmup, "reps": args.reps,
                      "first_launch_ms": first_launch_ms, "ms": float(np.median(ms_all)),
                      "ms_all": ms_all, "lookups": int(lookups_host.sum()), "out": args.out}))


if __name__ == "__main__":
    main()
