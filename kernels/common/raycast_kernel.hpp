// RayPort — the kernel itself, written once in a device-agnostic form.
//
// Both the CPU reference and the CUDA backend include THIS file and call the
// same shadeRay(). That is deliberate: it means any difference between the two
// outputs is a numerical/compiler difference, never a "we implemented the
// maths twice" difference. Contribution #1 of the paper depends on this.
#pragma once
#include "volume.hpp"

#ifdef __CUDACC__
#  define RP_HD __host__ __device__
#else
#  define RP_HD
#endif

namespace rayport {

RP_HD inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
RP_HD inline int   clampi(int v, int lo, int hi)       { return v < lo ? lo : (v > hi ? hi : v); }
RP_HD inline float lerpf(float a, float b, float t)    { return a + (b - a) * t; }

// ESS modes. Keep in sync with --ess on the command line.
enum EssMode { ESS_DENSE = 0, ESS_BRICK = 1, ESS_OCTREE = 2, ESS_DISTMAP = 3 };

RP_HD inline float voxelAt(const VolumeView& v, int x, int y, int z) {
    x = clampi(x, 0, v.n - 1);
    y = clampi(y, 0, v.n - 1);
    z = clampi(z, 0, v.n - 1);
    return (float)v.data[((size_t)z * v.n + y) * v.n + x];
}

// Trilinear sample at p, with p in [0,1]^3.
// NOTE: deliberately no lambda here — lambdas inside __host__ __device__
// functions need nvcc --extended-lambda, and a compile flag is not something
// the other four backends should have to know about.
RP_HD inline float sampleVolume(const VolumeView& v, float px, float py, float pz) {
    const float fx = px * v.n - 0.5f;
    const float fy = py * v.n - 0.5f;
    const float fz = pz * v.n - 0.5f;
    const int   x0 = (int)floorf(fx), y0 = (int)floorf(fy), z0 = (int)floorf(fz);
    const float tx = fx - x0, ty = fy - y0, tz = fz - z0;

    const float c00 = lerpf(voxelAt(v, x0, y0, z0),     voxelAt(v, x0 + 1, y0, z0),     tx);
    const float c10 = lerpf(voxelAt(v, x0, y0 + 1, z0), voxelAt(v, x0 + 1, y0 + 1, z0), tx);
    const float c01 = lerpf(voxelAt(v, x0, y0, z0 + 1), voxelAt(v, x0 + 1, y0, z0 + 1), tx);
    const float c11 = lerpf(voxelAt(v, x0, y0 + 1, z0 + 1), voxelAt(v, x0 + 1, y0 + 1, z0 + 1), tx);
    return lerpf(lerpf(c00, c10, ty), lerpf(c01, c11, ty), tz);
}

RP_HD inline bool slab(float o, float d, float lo, float hi, float& tmin, float& tmax) {
    if (fabsf(d) < 1e-12f) return o >= lo && o <= hi;
    float ta = (lo - o) / d, tb = (hi - o) / d;
    if (ta > tb) { const float s = ta; ta = tb; tb = s; }
    if (ta > tmin) tmin = ta;
    if (tb < tmax) tmax = tb;
    return tmin <= tmax;
}

RP_HD inline bool intersectBox(float ox, float oy, float oz, float dx, float dy, float dz,
                               float lx, float ly, float lz, float hx, float hy, float hz,
                               float& t0, float& t1) {
    float tmin = -1e30f, tmax = 1e30f;
    if (!slab(ox, dx, lx, hx, tmin, tmax)) return false;
    if (!slab(oy, dy, ly, hy, tmin, tmax)) return false;
    if (!slab(oz, dz, lz, hz, tmin, tmax)) return false;
    t0 = tmin; t1 = tmax;
    return true;
}

// Perspective primary ray for pixel (px, py). Identical for both backends.
RP_HD inline void cameraRay(const Camera& c, int px, int py,
                            float& ox, float& oy, float& oz,
                            float& dx, float& dy, float& dz) {
    const float fwd[3] = {c.target.x - c.pos.x, c.target.y - c.pos.y, c.target.z - c.pos.z};
    const float fl = sqrtf(fwd[0] * fwd[0] + fwd[1] * fwd[1] + fwd[2] * fwd[2]);
    const float f[3] = {fwd[0] / fl, fwd[1] / fl, fwd[2] / fl};

    float r[3] = {f[1] * c.up.z - f[2] * c.up.y,
                  f[2] * c.up.x - f[0] * c.up.z,
                  f[0] * c.up.y - f[1] * c.up.x};
    const float rl = sqrtf(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    for (int i = 0; i < 3; ++i) r[i] /= rl;

    const float u[3] = {r[1] * f[2] - r[2] * f[1],
                        r[2] * f[0] - r[0] * f[2],
                        r[0] * f[1] - r[1] * f[0]};

    const float tanHalf = tanf(c.fovYdeg * 0.5f * 3.14159265358979f / 180.f);
    const float aspect  = (float)c.width / (float)c.height;
    const float ndcX = (2.f * ((float)px + 0.5f) / (float)c.width - 1.f) * aspect * tanHalf;
    const float ndcY = (1.f - 2.f * ((float)py + 0.5f) / (float)c.height) * tanHalf;

    float dir[3] = {f[0] + r[0] * ndcX + u[0] * ndcY,
                    f[1] + r[1] * ndcX + u[1] * ndcY,
                    f[2] + r[2] * ndcX + u[2] * ndcY};
    const float dl = sqrtf(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
    for (int i = 0; i < 3; ++i) dir[i] /= dl;

    ox = c.pos.x; oy = c.pos.y; oz = c.pos.z;
    dx = dir[0];  dy = dir[1];  dz = dir[2];
}

struct Scene {
    VolumeView   vol;
    const float* tf       = nullptr;  // kTFSize*4, RGBA
    Camera       cam;
    float        dt       = 1.f / 512.f;  // world units per march step
    int          essMode  = ESS_DENSE;
    int          maxSteps = 8192;
};

// Front-to-back compositing. Returns RGB in [0,1].
//
// ESS strategies:
//   - ESS_BRICK  (worked example): macro-cell occupancy grid, exact with
//     phase-aligned skip + 1-voxel dilation (F4).
//   - ESS_DISTMAP (implemented): city-block distance transform of the dilated
//     occupancy; advance by half the Manhattan distance (conservative: Manhattan
//     distance >= Euclidean, so half of it cannot overshoot the nearest
//     occupied voxel), phase-aligned to the dense march's grid. Verified exact
//     (max diff 0) on CPU and CUDA at 128^3 and 256^3.
//   - ESS_OCTREE (TODO, weeks 2-3): hierarchical traversal; not yet implemented.
RP_HD inline void shadeRay(const Scene& s, float ox, float oy, float oz,
                           float dx, float dy, float dz, float* rgbOut,
                           int* samplesOut = nullptr) {
    float t0, t1;
    if (!intersectBox(ox, oy, oz, dx, dy, dz, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, t0, t1)) {
        rgbOut[0] = rgbOut[1] = rgbOut[2] = 0.f;
        if (samplesOut) *samplesOut = 0;
        return;
    }
    if (t0 < 0.f) t0 = 0.f;

    const float invN   = 1.f / (float)s.vol.n;
    const float brickW = (float)s.vol.brick * invN;

    float accR = 0.f, accG = 0.f, accB = 0.f, T = 1.f;
    float t = t0;
    int   steps = 0;
    int   lookups = 0;   // actual trilinear samples, i.e. work really done

    // RP_KERNEL_BEGIN
    while (t < t1 && T > 1e-3f && steps < s.maxSteps) {
        const float px = ox + dx * t;
        const float py = oy + dy * t;
        const float pz = oz + dz * t;

        if (s.essMode == ESS_BRICK && s.vol.brickMax) {
            const int bx = clampi((int)(px * s.vol.n) / s.vol.brick, 0, s.vol.nb - 1);
            const int by = clampi((int)(py * s.vol.n) / s.vol.brick, 0, s.vol.nb - 1);
            const int bz = clampi((int)(pz * s.vol.n) / s.vol.brick, 0, s.vol.nb - 1);
            if (s.vol.brickMax[((size_t)bz * s.vol.nb + by) * s.vol.nb + bx] == 0) {
                float a0, a1;
                const float lx = bx * brickW, ly = by * brickW, lz = bz * brickW;
                if (intersectBox(ox, oy, oz, dx, dy, dz, lx, ly, lz,
                                 lx + brickW, ly + brickW, lz + brickW, a0, a1)) {
                    // PHASE-ALIGNED SKIP.
                    // Naively jumping to `a1 + dt/2` re-phases the march, so the
                    // skipping and dense paths then sample the volume at different
                    // positions and can never agree -- which was the dominant source
                    // of the measured image difference, not trilinear reach.
                    // Landing on the next point of the SAME grid the dense march
                    // uses (t0 + k*dt) keeps the two marches comparable.
                    const float rel = (a1 - t0) / s.dt;
                    float k = floorf(rel) + 1.f;
                    if (k < 1.f) k = 1.f;
                    const float nt = t0 + k * s.dt;
                    t = nt > t ? nt : t + s.dt;   // always make progress
                    ++steps;
                    continue;
                }
            }
        }

        if (s.essMode == ESS_OCTREE && s.vol.octMax && s.vol.subMax) {
            // Level 1: octant.
            const int oix = (px >= 0.5f) ? 1 : 0;
            const int oiy = (py >= 0.5f) ? 1 : 0;
            const int oiz = (pz >= 0.5f) ? 1 : 0;
            const int oct = oix | (oiy << 1) | (oiz << 2);
            if (s.vol.octMax[oct] == 0) {
                const float lx = oix * 0.5f, ly = oiy * 0.5f, lz = oiz * 0.5f;
                float a0, a1;
                if (intersectBox(ox, oy, oz, dx, dy, dz, lx, ly, lz, lx+0.5f, ly+0.5f, lz+0.5f, a0, a1)) {
                    const float rel = (a1 - t0) / s.dt;
                    float k = floorf(rel) + 1.f; if (k < 1.f) k = 1.f;
                    float nt = t0 + k * s.dt; if (nt <= t) nt = t + s.dt;
                    if (nt < t1) { t = nt; ++steps; continue; }
                }
            } else {
                // Level 2: sub-octant within the octant.
                const float ox0 = oix * 0.5f, oy0 = oiy * 0.5f, oz0 = oiz * 0.5f;
                const int six = ((px - ox0) >= 0.25f) ? 1 : 0;
                const int siy = ((py - oy0) >= 0.25f) ? 1 : 0;
                const int siz = ((pz - oz0) >= 0.25f) ? 1 : 0;
                const int sub = six | (siy << 1) | (siz << 2);
                if (s.vol.subMax[oct * 8 + sub] == 0) {
                    const float lx = ox0 + six * 0.25f;
                    const float ly = oy0 + siy * 0.25f;
                    const float lz = oz0 + siz * 0.25f;
                    float a0, a1;
                    if (intersectBox(ox, oy, oz, dx, dy, dz, lx, ly, lz, lx+0.25f, ly+0.25f, lz+0.25f, a0, a1)) {
                        const float rel = (a1 - t0) / s.dt;
                        float k = floorf(rel) + 1.f; if (k < 1.f) k = 1.f;
                        float nt = t0 + k * s.dt; if (nt <= t) nt = t + s.dt;
                        if (nt < t1) { t = nt; ++steps; continue; }
                    }
                }
            }
        }

        if (s.essMode == ESS_DISTMAP && s.vol.dist) {
            const int ix = clampi((int)(px * (float)s.vol.n), 0, s.vol.n - 1);
            const int iy = clampi((int)(py * (float)s.vol.n), 0, s.vol.n - 1);
            const int iz = clampi((int)(pz * (float)s.vol.n), 0, s.vol.n - 1);
            const float dd = s.vol.dist[((size_t)iz * s.vol.n + iy) * s.vol.n + ix];
            if (dd >= 1.0f) {
                const float voxelSize = 1.f / (float)s.vol.n;
                // Manhattan distance >= Euclidean distance, so advancing by the full
                // Manhattan distance can overshoot the nearest occupied voxel. We
                // therefore advance by half of it, which is a safe lower bound
                // (Manhattan/2 <= Manhattan/sqrt(3) <= Euclidean). Phase-aligned:
                // land on the same grid the dense march uses.
                float nt = t + (dd * 0.5f) * voxelSize;
                const float rel = (nt - t0) / s.dt;
                float k = floorf(rel);
                if (k < 1.f) k = 1.f;
                nt = t0 + k * s.dt;
                if (nt <= t) nt = t + s.dt;
                if (nt < t1) { t = nt; ++steps; continue; }
            }
        }

        const float v  = sampleVolume(s.vol, px, py, pz);
        ++lookups;
        const int   ti = clampi((int)(v * (float)(kTFSize - 1) + 0.5f), 0, kTFSize - 1);
        const float* c = s.tf + ti * 4;
        const float  a = c[3];
        if (a > 0.f) {
            accR += T * a * c[0];
            accG += T * a * c[1];
            accB += T * a * c[2];
            T *= (1.f - a);
        }
        t += s.dt;
        ++steps;
    }
    // RP_KERNEL_END

    // Counting lookups (not loop iterations) is what makes the ESS result
    // interpretable: it separates "work removed" from "time saved", and it is the
    // counter-free throughput metric the paper reports as MTPL/s. ncu cannot be
    // used on this machine (GPU performance counters need elevation).
    if (samplesOut) *samplesOut = lookups;

    rgbOut[0] = clampf(accR, 0.f, 1.f);
    rgbOut[1] = clampf(accG, 0.f, 1.f);
    rgbOut[2] = clampf(accB, 0.f, 1.f);
}

}  // namespace rayport
