// RayPort — shared host-side volume, camera and transfer-function code.
// INTERFACE IS FROZEN. See spec/kernel_spec.md before changing anything here.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace rayport {

constexpr int kTFSize = 256;

struct Vec3 { float x, y, z; };

inline Vec3  operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3  operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3  operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3  cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline Vec3 normalize(Vec3 a) {
    const float l = std::sqrt(dot(a, a));
    return l > 0.f ? a * (1.f / l) : a;
}

struct Camera {
    Vec3  pos{0.f, 0.f, 3.f};
    Vec3  target{0.5f, 0.5f, 0.5f};
    Vec3  up{0.f, 1.f, 0.f};
    float fovYdeg = 45.f;
    int   width   = 512;
    int   height  = 512;
};

// POD view of the volume handed to the kernel. Deliberately free of std::vector
// so the CPU and CUDA backends consume the *same* struct — that is what makes
// the equivalence check in the paper meaningful.
struct VolumeView {
    int            n        = 0;
    int            brick    = 0;
    int            nb       = 0;
    const uint8_t* data     = nullptr;
    const uint8_t* brickMax = nullptr;  // nb^3, max intensity per brick
    const uint8_t* octMax   = nullptr;  // 8, max per octant (dilated)
    const uint8_t* subMax   = nullptr;  // 64, max per sub-octant (dilated)
    const float*   dist     = nullptr;  // distance-map ESS
};

struct Volume {
    int                  n = 0;      // cubic resolution
    std::vector<uint8_t> data;       // n^3
    int                  brick = 8;  // brick edge length in voxels
    int                  nb    = 0;  // bricks per axis
    std::vector<uint8_t> brickMax;
    std::vector<uint8_t> octMax;     // 8
    std::vector<uint8_t> subMax;     // 64
    std::vector<float>   dist;       // distance-map ESS

    bool ok() const { return n > 0 && data.size() == (size_t)n * n * n; }

    // Macro-cell occupancy grid. `brickMax` == 0 means "every voxel in this
    // brick is 0". Skipping such a brick is only sound because the transfer
    // function maps intensity 0 to alpha 0 — see spec/kernel_spec.md.
    //
    // `dilate` widens the region each brick's maximum is taken over, by that many
    // voxels on every side. This exists to fix a measured quality loss: trilinear
    // interpolation reaches ONE voxel past a brick boundary, so a sample inside a
    // nominally empty brick can still read a non-empty neighbour. With dilate=1 the
    // mask becomes conservative with respect to that reach, so skipping is exact.
    // See docs/FINDINGS.md F2/F4.
    void buildBricks(int brickEdge, int dilate = 0) {
        brick = brickEdge > 0 ? brickEdge : 8;
        nb    = (n + brick - 1) / brick;
        const int d = dilate > 0 ? dilate : 0;
        brickMax.assign((size_t)nb * nb * nb, 0);
        for (int bz = 0; bz < nb; ++bz)
            for (int by = 0; by < nb; ++by)
                for (int bx = 0; bx < nb; ++bx) {
                    int m = 0;
                    const int z0 = std::max(0, bz * brick - d);
                    const int y0 = std::max(0, by * brick - d);
                    const int x0 = std::max(0, bx * brick - d);
                    const int z1 = std::min(n, (bz + 1) * brick + d);
                    const int y1 = std::min(n, (by + 1) * brick + d);
                    const int x1 = std::min(n, (bx + 1) * brick + d);
                    for (int z = z0; z < z1; ++z)
                        for (int y = y0; y < y1; ++y)
                            for (int x = x0; x < x1; ++x) {
                                const int v = data[((size_t)z * n + y) * n + x];
                                if (v > m) m = v;
                            }
                    brickMax[((size_t)bz * nb + by) * nb + bx] = (uint8_t)m;
                }
    }

    // City-block (Manhattan) distance transform of the (dilated) occupancy.
    // dist[i] = Manhattan distance, in voxels, from voxel i to the nearest
    // voxel that is non-zero in the dilated occupancy. A voxel is "occupied"
    // (distance 0) if any voxel within Manhattan distance `dilate` of it is
    // non-zero; this mirrors buildBricks' dilation, which accounts for the
    // one-voxel trilinear interpolation reach (F4).
    //
    // Used by the ESS_DISTMAP skipping path: a non-zero distance means the
    // march can advance by that many voxels without sampling a non-empty
    // voxel. Conservative: Manhattan distance >= Euclidean distance, so the
    // advance is an upper bound on the safe Euclidean skip (see FINDINGS for
    // the exactness verification).
    void buildDistMap(int dilate = 1) {
        if (n <= 0 || data.empty()) return;
        const int d = dilate > 0 ? dilate : 1;
        const size_t N = (size_t)n * n * n;
        // Dilated occupancy: occ[i] = 1 if any voxel within Manhattan distance
        // `d` of i is non-zero.
        std::vector<uint8_t> occ(N, 0);
        for (int z = 0; z < n; ++z)
            for (int y = 0; y < n; ++y)
                for (int x = 0; x < n; ++x) {
                    bool any = false;
                    for (int dz = -d; dz <= d && !any; ++dz)
                        for (int dy = -d; dy <= d && !any; ++dy)
                            for (int dx = -d; dx <= d && !any; ++dx) {
                                if (std::max({std::abs(dx), std::abs(dy), std::abs(dz)}) > d) continue;
                                const int xx = x + dx, yy = y + dy, zz = z + dz;
                                if (xx < 0 || xx >= n || yy < 0 || yy >= n || zz < 0 || zz >= n) continue;
                                if (data[((size_t)zz * n + yy) * n + xx] > 0) { any = true; }
                            }
                    occ[((size_t)z * n + y) * n + x] = any ? 1 : 0;
                }
        // Distance transform: dist = Manhattan distance to nearest occ==1.
        // Init: 0 if occupied, INF otherwise.
        const int INF = n * 3 + 5;
        dist.assign(N, (float)INF);
        for (size_t i = 0; i < N; ++i) if (occ[i]) dist[i] = 0.f;
        // Pass X
        for (int z = 0; z < n; ++z)
            for (int y = 0; y < n; ++y) {
                // forward
                for (int x = 1; x < n; ++x) {
                    float v = dist[((size_t)z * n + y) * n + (x-1)] + 1.f;
                    if (v < dist[((size_t)z * n + y) * n + x])
                        dist[((size_t)z * n + y) * n + x] = v;
                }
                // backward
                for (int x = n-2; x >= 0; --x) {
                    float v = dist[((size_t)z * n + y) * n + (x+1)] + 1.f;
                    if (v < dist[((size_t)z * n + y) * n + x])
                        dist[((size_t)z * n + y) * n + x] = v;
                }
            }
        // Pass Y
        for (int z = 0; z < n; ++z)
            for (int x = 0; x < n; ++x) {
                for (int y = 1; y < n; ++y) {
                    float v = dist[((size_t)z * n + (y-1)) * n + x] + 1.f;
                    if (v < dist[((size_t)z * n + y) * n + x])
                        dist[((size_t)z * n + y) * n + x] = v;
                }
                for (int y = n-2; y >= 0; --y) {
                    float v = dist[((size_t)z * n + (y+1)) * n + x] + 1.f;
                    if (v < dist[((size_t)z * n + y) * n + x])
                        dist[((size_t)z * n + y) * n + x] = v;
                }
            }
        // Pass Z
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x) {
                for (int z = 1; z < n; ++z) {
                    float v = dist[((size_t)(z-1) * n + y) * n + x] + 1.f;
                    if (v < dist[((size_t)z * n + y) * n + x])
                        dist[((size_t)z * n + y) * n + x] = v;
                }
                for (int z = n-2; z >= 0; --z) {
                    float v = dist[((size_t)(z+1) * n + y) * n + x] + 1.f;
                    if (v < dist[((size_t)z * n + y) * n + x])
                        dist[((size_t)z * n + y) * n + x] = v;
                }
            }
    }

    // Two-level hierarchical (octant) occupancy. Each octant is one eighth of
    // the volume; each sub-octant is one eighth of an octant. Dilation (Chebyshev,
    // 1 voxel) makes the test conservative w.r.t. trilinear reach, mirroring
    // buildBricks. Used by the ESS_OCTREE skipping path.
    void buildOctree(int dilate = 1) {
        const int d = dilate > 0 ? dilate : 1;
        octMax.assign(8, 0);
        subMax.assign(64, 0);
        for (int o = 0; o < 8; ++o) {
            const int ox0 = (o & 1) ? n / 2 : 0;
            const int oy0 = (o & 2) ? n / 2 : 0;
            const int oz0 = (o & 4) ? n / 2 : 0;
            const int ox1 = (o & 1) ? n : n / 2;
            const int oy1 = (o & 2) ? n : n / 2;
            const int oz1 = (o & 4) ? n : n / 2;
            int m = 0;
            for (int z = std::max(0, oz0 - d); z < std::min(n, oz1 + d); ++z)
                for (int y = std::max(0, oy0 - d); y < std::min(n, oy1 + d); ++y)
                    for (int x = std::max(0, ox0 - d); x < std::min(n, ox1 + d); ++x) {
                        const int v = data[((size_t)z * n + y) * n + x];
                        if (v > m) m = v;
                    }
            octMax[o] = (uint8_t)m;
            for (int s = 0; s < 8; ++s) {
                const int sx0 = ox0 + ((s & 1) ? (ox1 - ox0) / 2 : 0);
                const int sy0 = oy0 + ((s & 2) ? (oy1 - oy0) / 2 : 0);
                const int sz0 = oz0 + ((s & 4) ? (oz1 - oz0) / 2 : 0);
                const int sx1 = ox0 + ((s & 1) ? (ox1 - ox0) : (ox1 - ox0) / 2);
                const int sy1 = oy0 + ((s & 2) ? (oy1 - oy0) : (oy1 - oy0) / 2);
                const int sz1 = oz0 + ((s & 4) ? (oz1 - oz0) : (oz1 - oz0) / 2);
                int mm = 0;
                for (int z = std::max(0, sz0 - d); z < std::min(n, sz1 + d); ++z)
                    for (int y = std::max(0, sy0 - d); y < std::min(n, sy1 + d); ++y)
                        for (int x = std::max(0, sx0 - d); x < std::min(n, sx1 + d); ++x) {
                            const int v = data[((size_t)z * n + y) * n + x];
                            if (v > mm) mm = v;
                        }
                subMax[o * 8 + s] = (uint8_t)mm;
            }
        }
    }

    VolumeView view() const {
        VolumeView v;
        v.n        = n;
        v.brick    = brick;
        v.nb       = nb;
        v.data     = data.empty() ? nullptr : data.data();
        v.brickMax = brickMax.empty() ? nullptr : brickMax.data();
        v.octMax   = octMax.empty() ? nullptr : octMax.data();
        v.subMax   = subMax.empty() ? nullptr : subMax.data();
        v.dist     = dist.empty() ? nullptr : dist.data();
        return v;
    }
};

// Transfer function: kTFSize RGBA entries. Must satisfy alpha(0) == 0 for ESS.
inline void makeGrayscaleTF(float* out /* kTFSize*4 */) {
    for (int i = 0; i < kTFSize; ++i) {
        const float v = (float)i / (float)(kTFSize - 1);
        out[i * 4 + 0] = v;
        out[i * 4 + 1] = v;
        out[i * 4 + 2] = v;
        out[i * 4 + 3] = v * v;   // alpha(0) == 0 exactly
    }
}

// ---------------------------------------------------------------- volume I/O
// File layout: magic "RAYPVOL1" | int32 n | n^3 uint8
inline bool saveVolume(const std::string& path, const Volume& v) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const char magic[8] = {'R', 'A', 'Y', 'P', 'V', 'O', 'L', '1'};
    std::fwrite(magic, 1, 8, f);
    std::fwrite(&v.n, sizeof(int), 1, f);
    std::fwrite(v.data.data(), 1, v.data.size(), f);
    std::fclose(f);
    return true;
}

inline bool loadVolume(const std::string& path, Volume& v, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    char magic[8] = {0};
    if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "RAYPVOL1", 8) != 0) {
        err = "bad magic in " + path; std::fclose(f); return false;
    }
    int n = 0;
    if (std::fread(&n, sizeof(int), 1, f) != 1 || n <= 0 || n > 4096) {
        err = "bad resolution"; std::fclose(f); return false;
    }
    v.n = n;
    v.data.resize((size_t)n * n * n);
    const size_t got = std::fread(v.data.data(), 1, v.data.size(), f);
    std::fclose(f);
    if (got != v.data.size()) { err = "truncated volume"; return false; }
    return true;
}

// ------------------------------------------------------------------- image out
// Every binary emits one JSON line as its result transport. Windows paths contain
// backslashes, which are not legal JSON escapes — so always pass paths through
// this before printing them, or the harness silently fails to parse the line.
inline std::string jsonEscape(const std::string& s) {
    std::string r;
    r.reserve(s.size() + 8);
    for (const char c : s) {
        if (c == '\\' || c == '"') { r += '\\'; r += c; }
        else if ((unsigned char)c < 0x20) { r += '?'; }
        else { r += c; }
    }
    return r;
}

inline bool writePPM(const std::string& path, const std::vector<uint8_t>& rgb,
                     int w, int h) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    std::fprintf(f, "P6\n%d %d\n255\n", w, h);
    std::fwrite(rgb.data(), 1, rgb.size(), f);
    std::fclose(f);
    return true;
}

}  // namespace rayport
