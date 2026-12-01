// RayPort — SIMD backend (rung 7): 8 rays wide, AVX2.
//
// INDEPENDENT IMPLEMENTATION. This file deliberately does NOT include
// kernels/common/raycast_kernel.hpp. Per spec/kernel_spec.md section 8, a backend must
// express the kernel in its own idiom or the effort metric measures wiring rather than
// expression. It shares only volume.hpp (file I/O, transfer function, brick grid), which
// is not the kernel. The consequence is useful: this becomes a THIRD independent
// implementation that must still agree with the reference to within one 8-bit level.
//
// What is vectorised and what is not, honestly:
//   * 8 lanes = 8 adjacent pixels. Ray setup is scalar-per-lane (sqrt/tan have no cheap
//     exact AVX2 equivalent, and doing them approximately would break equivalence).
//   * The trilinear lerp chain (7 lerps), the transfer-function lookup
//     (_mm256_i32gather_ps), and the front-to-back compositing are all 8-wide.
//   * The 8 voxel gathers per lane are scalar byte loads assembled into vectors. AVX2
//     has no byte gather, so this is a hard limit — and it is the interesting part:
//     a bandwidth/latency-bound kernel spends its time in the gathers, not the lerps,
//     which predicts that this rung will not scale like the arithmetic suggests.
//
// Correctness target: identical images to the scalar reference within 1 LSB.

#include <immintrin.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../common/volume.hpp"

using namespace rayport;

namespace {

constexpr int LANES = 8;

inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }

// __builtin_popcount is GCC/Clang; MSVC has __popcnt. This is portable and the counts
// are tiny, so the loop costs nothing measurable.
inline int popcount32(unsigned v) {
    int c = 0;
    while (v) { v &= (v - 1); ++c; }
    return c;
}

// ---------------------------------------------------------------- ray setup (scalar)
struct Ray {
    float ox, oy, oz, dx, dy, dz, t0, t1;
    int   miss;
};

inline bool slab(float o, float d, float lo, float hi, float& tmin, float& tmax) {
    if (std::fabs(d) < 1e-12f) return o >= lo && o <= hi;
    float ta = (lo - o) / d, tb = (hi - o) / d;
    if (ta > tb) { const float s = ta; ta = tb; tb = s; }
    if (ta > tmin) tmin = ta;
    if (tb < tmax) tmax = tb;
    return tmin <= tmax;
}

// ------------------------------------------------------- brick skip (scalar control)
// Control flow is inherently divergent between lanes, so skip decisions stay scalar and
// only the arithmetic is vectorised. Said plainly because a reader will notice.
inline float brickExitT(float ox, float oy, float oz, float dx, float dy, float dz,
                        float lx, float ly, float lz, float w) {
    float tmin = -1e30f, tmax = 1e30f;
    if (!slab(ox, dx, lx, lx + w, tmin, tmax)) return 0.f;
    if (!slab(oy, dy, ly, ly + w, tmin, tmax)) return 0.f;
    if (!slab(oz, dz, lz, lz + w, tmin, tmax)) return 0.f;
    return tmax;
}

struct SceneLite {
    VolumeView   vol;
    const float* tf;
    Camera       cam;
    float        dt;
    int          essMode;
    int          maxSteps;
};

// --------------------------------------------------------------------- AVX2 helpers
inline __m256 load8(const float* p) { return _mm256_loadu_ps(p); }
inline void   store8(float* p, __m256 v) { _mm256_storeu_ps(p, v); }

// Gather 8 voxel intensities at the given clamped integer coords, one per lane.
inline __m256 gatherVoxels(const VolumeView& v, const int* ix, const int* iy, const int* iz) {
    float tmp[LANES];
    for (int l = 0; l < LANES; ++l) {
        const int x = clampi(ix[l], 0, v.n - 1);
        const int y = clampi(iy[l], 0, v.n - 1);
        const int z = clampi(iz[l], 0, v.n - 1);
        tmp[l] = (float)v.data[((size_t)z * v.n + y) * v.n + x];
    }
    return load8(tmp);
}

}  // namespace

int main(int argc, char** argv) {
    std::string volPath, outPath = "simd.ppm", essName = "dense";
    Camera cam;
    cam.width = cam.height = 512;
    int samples = 512, brickEdge = 8, reps = 1, brickDilate = 0, warmup = 0;
    float yaw = 0.f, pitch = 20.f, dist = 3.f;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&](const char* n) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", n); std::exit(2); }
            return argv[++i];
        };
        if      (a == "--volume")  volPath = val("--volume");
        else if (a == "--out")     outPath = val("--out");
        else if (a == "--ess")     essName = val("--ess");
        else if (a == "--width")   cam.width  = std::stoi(val("--width"));
        else if (a == "--height")  cam.height = std::stoi(val("--height"));
        else if (a == "--samples") samples    = std::stoi(val("--samples"));
        else if (a == "--brick")   brickEdge  = std::stoi(val("--brick"));
        else if (a == "--brick-dilate") brickDilate = std::stoi(val("--brick-dilate"));
        else if (a == "--fov")     cam.fovYdeg = std::stof(val("--fov"));
        else if (a == "--yaw")     yaw    = std::stof(val("--yaw"));
        else if (a == "--pitch")   pitch  = std::stof(val("--pitch"));
        else if (a == "--dist")    dist   = std::stof(val("--dist"));
        else if (a == "--reps")    reps   = std::stoi(val("--reps"));
        else if (a == "--warmup")  warmup = std::stoi(val("--warmup"));
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (volPath.empty()) { std::fprintf(stderr, "usage: --volume V.vol [--out o.ppm]\n"); return 2; }

    Volume vol;
    std::string err;
    if (!loadVolume(volPath, vol, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    vol.buildBricks(brickEdge, brickDilate);

    int essMode = 0;
    if (essName == "brick") essMode = 1;
    else if (essName != "dense") {
        std::fprintf(stderr, "[simd] only dense|brick implemented, got '%s'\n", essName.c_str());
        return 2;
    }

    if (cam.width % LANES != 0) { cam.width -= cam.width % LANES; }
    if (cam.width <= 0) { std::fprintf(stderr, "width must be a positive multiple of 8\n"); return 2; }

    const float cy = std::cos(pitch * 3.14159265f / 180.f);
    const float sy = std::sin(pitch * 3.14159265f / 180.f);
    const float yr = yaw * 3.14159265f / 180.f;
    cam.pos    = {0.5f + std::sin(yr) * cy * dist, 0.5f + sy * dist, 0.5f + std::cos(yr) * cy * dist};
    cam.target = {0.5f, 0.5f, 0.5f};

    float tfHost[kTFSize * 4];
    makeGrayscaleTF(tfHost);

    SceneLite s;
    s.vol      = vol.view();
    s.tf       = tfHost;
    s.cam      = cam;
    s.dt       = 1.f / (float)samples;
    s.essMode  = essMode;
    s.maxSteps = 8192;

    // camera basis, computed once (same values as the reference: same inputs)
    const float fwd[3] = {cam.target.x - cam.pos.x, cam.target.y - cam.pos.y, cam.target.z - cam.pos.z};
    const float fl = std::sqrt(fwd[0] * fwd[0] + fwd[1] * fwd[1] + fwd[2] * fwd[2]);
    const float f[3] = {fwd[0] / fl, fwd[1] / fl, fwd[2] / fl};
    float r[3] = {f[1] * cam.up.z - f[2] * cam.up.y,
                  f[2] * cam.up.x - f[0] * cam.up.z,
                  f[0] * cam.up.y - f[1] * cam.up.x};
    const float rl = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    for (int i = 0; i < 3; ++i) r[i] /= rl;
    const float u[3] = {r[1] * f[2] - r[2] * f[1],
                        r[2] * f[0] - r[0] * f[2],
                        r[0] * f[1] - r[1] * f[0]};
    const float tanHalf = std::tan(cam.fovYdeg * 0.5f * 3.14159265f / 180.f);
    const float aspect  = (float)cam.width / (float)cam.height;

    std::vector<uint8_t> rgb((size_t)cam.width * cam.height * 3);
    std::vector<Ray> rays((size_t)cam.width);

    auto renderOnce = [&](unsigned long long* lookupsOut) -> double {
        const auto t0c = std::chrono::high_resolution_clock::now();
        unsigned long long lookups = 0;

        for (int y = 0; y < cam.height; ++y) {
            // ---- scalar ray setup for one row
            for (int x = 0; x < cam.width; ++x) {
                Ray& R = rays[x];
                const float ndcX = (2.f * ((float)x + 0.5f) / (float)cam.width - 1.f) * aspect * tanHalf;
                const float ndcY = (1.f - 2.f * ((float)y + 0.5f) / (float)cam.height) * tanHalf;
                float d[3] = {f[0] + r[0] * ndcX + u[0] * ndcY,
                              f[1] + r[1] * ndcX + u[1] * ndcY,
                              f[2] + r[2] * ndcX + u[2] * ndcY};
                const float dl = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                for (int i = 0; i < 3; ++i) d[i] /= dl;
                R.ox = cam.pos.x; R.oy = cam.pos.y; R.oz = cam.pos.z;
                R.dx = d[0];      R.dy = d[1];      R.dz = d[2];
                float ta = -1e30f, tb = 1e30f;
                R.miss = 1;
                if (slab(R.ox, R.dx, 0.f, 1.f, ta, tb) &&
                    slab(R.oy, R.dy, 0.f, 1.f, ta, tb) &&
                    slab(R.oz, R.dz, 0.f, 1.f, ta, tb)) {
                    R.t0 = ta < 0.f ? 0.f : ta;
                    R.t1 = tb;
                    R.miss = (R.t1 <= R.t0) ? 1 : 0;
                }
                if (R.miss) { R.t0 = R.t1 = 0.f; }
            }

            // ---- 8-wide marching
            for (int xb = 0; xb < cam.width; xb += LANES) {
                float tv[LANES], t0v[LANES];
                float accR[LANES], accG[LANES], accB[LANES], Tv[LANES];
                for (int l = 0; l < LANES; ++l) {
                    const Ray& R = rays[xb + l];
                    t0v[l] = R.t0;
                    tv[l] = R.t0;
                    accR[l] = accG[l] = accB[l] = 0.f;
                    Tv[l] = R.miss ? 0.f : 1.f;   // T=0 marks an inactive lane
                }

                __m256 vt = load8(tv);
                __m256 vR = load8(accR), vG = load8(accG), vB = load8(accB), vT = load8(Tv);

                // Hoisted per-block constants: t1 and the ray directions do not change
                // during the march. Rebuilding them every step would dominate the loop.
                float t1a[LANES], dxa[LANES], dya[LANES], dza[LANES];
                for (int l = 0; l < LANES; ++l) {
                    const Ray& R = rays[xb + l];
                    t1a[l] = R.t1; dxa[l] = R.dx; dya[l] = R.dy; dza[l] = R.dz;
                }
                const __m256 t1v = load8(t1a);
                const __m256 vdx = load8(dxa), vdy = load8(dya), vdz = load8(dza);
                const __m256 voxB = _mm256_set1_ps(cam.pos.x);
                const __m256 voyB = _mm256_set1_ps(cam.pos.y);
                const __m256 vozB = _mm256_set1_ps(cam.pos.z);

                for (int step = 0; step < s.maxSteps; ++step) {
                    // active = T > 1e-3 and t < t1
                    float tarr[LANES];
                    const __m256 live = _mm256_and_ps(
                        _mm256_cmp_ps(vT, _mm256_set1_ps(1e-3f), _CMP_GT_OQ),
                        _mm256_cmp_ps(vt, t1v, _CMP_LT_OQ));
                    if (_mm256_movemask_ps(live) == 0) break;

                    const __m256 px = _mm256_add_ps(voxB, _mm256_mul_ps(vdx, vt));
                    const __m256 py = _mm256_add_ps(voyB, _mm256_mul_ps(vdy, vt));
                    const __m256 pz = _mm256_add_ps(vozB, _mm256_mul_ps(vdz, vt));

                    float pxa[LANES], pya[LANES], pza[LANES], ta[LANES];
                    store8(pxa, px); store8(pya, py); store8(pza, pz); store8(ta, vt);
                    const int lm = _mm256_movemask_ps(live);

                    // ---- per-lane: skip decision, or mark for sampling
                    int sampleMask = 0;
                    for (int l = 0; l < LANES; ++l) {
                        if (!(lm & (1 << l))) continue;
                        const Ray& R = rays[xb + l];
                        if (s.essMode == 1 && s.vol.brickMax) {
                            const int n = s.vol.n, bk = s.vol.brick;
                            const int bi = clampi((int)(pxa[l] * n) / bk, 0, s.vol.nb - 1);
                            const int bj = clampi((int)(pya[l] * n) / bk, 0, s.vol.nb - 1);
                            const int bkk = clampi((int)(pza[l] * n) / bk, 0, s.vol.nb - 1);
                            if (s.vol.brickMax[((size_t)bkk * s.vol.nb + bj) * s.vol.nb + bi] == 0) {
                                const float w = (float)bk / (float)n;
                                const float be = brickExitT(R.ox, R.oy, R.oz, R.dx, R.dy, R.dz,
                                                            bi * w, bj * w, bkk * w, w);
                                if (be > 0.f) {
                                    // phase-aligned landing on the sample grid (F4)
                                    const float rel = (be - R.t0) / s.dt;
                                    float k = std::floor(rel) + 1.f;
                                    if (k < 1.f) k = 1.f;
                                    const float nt = R.t0 + k * s.dt;
                                    ta[l] = nt > ta[l] ? nt : ta[l] + s.dt;
                                    continue;
                                }
                            }
                        }
                        sampleMask |= (1 << l);
                    }
                    store8(tarr, load8(ta));
                    vt = load8(ta);

                    // Per-lane step advance. A lane that SKIPPED already had its t moved
                    // forward and must not also receive +dt -- the reference's `continue`
                    // skips the advance. Applying dt to every lane made the brick path
                    // take 2% more samples than the reference.
                    float addv[LANES];
                    for (int l = 0; l < LANES; ++l) addv[l] = 0.f;

                    if (sampleMask) {
                        // ---- 8-wide trilinear
                        int ix0[LANES], iy0[LANES], iz0[LANES];
                        float tx[LANES], ty[LANES], tz[LANES];
                        const float n = (float)s.vol.n;
                        for (int l = 0; l < LANES; ++l) {
                            const float fx = pxa[l] * n - 0.5f;
                            const float fy = pya[l] * n - 0.5f;
                            const float fz = pza[l] * n - 0.5f;
                            ix0[l] = (int)std::floor(fx);
                            iy0[l] = (int)std::floor(fy);
                            iz0[l] = (int)std::floor(fz);
                            tx[l] = fx - ix0[l];
                            ty[l] = fy - iy0[l];
                            tz[l] = fz - iz0[l];
                        }
                        int ixa[LANES], iya[LANES], iza[LANES];
                        for (int l = 0; l < LANES; ++l) { ixa[l] = ix0[l] + 1; iya[l] = iy0[l] + 1; iza[l] = iz0[l] + 1; }

                        __m256 c000 = gatherVoxels(s.vol, ix0, iy0, iz0);
                        __m256 c100 = gatherVoxels(s.vol, ixa, iy0, iz0);
                        __m256 c010 = gatherVoxels(s.vol, ix0, iya, iz0);
                        __m256 c110 = gatherVoxels(s.vol, ixa, iya, iz0);
                        __m256 c001 = gatherVoxels(s.vol, ix0, iy0, iza);
                        __m256 c101 = gatherVoxels(s.vol, ixa, iy0, iza);
                        __m256 c011 = gatherVoxels(s.vol, ix0, iya, iza);
                        __m256 c111 = gatherVoxels(s.vol, ixa, iya, iza);

                        __m256 vtx = load8(tx), vty = load8(ty), vtz = load8(tz);
                        auto lerp8 = [](__m256 a, __m256 b, __m256 t) {
                            return _mm256_add_ps(a, _mm256_mul_ps(_mm256_sub_ps(b, a), t));
                        };
                        __m256 c00 = lerp8(c000, c100, vtx);
                        __m256 c10 = lerp8(c010, c110, vtx);
                        __m256 c01 = lerp8(c001, c101, vtx);
                        __m256 c11 = lerp8(c011, c111, vtx);
                        __m256 v = lerp8(lerp8(c00, c10, vty), lerp8(c01, c11, vty), vtz);

                        // Transfer function index. The reference does
                        //     clamp((int)(v * 255 + 0.5))
                        // i.e. add half then TRUNCATE toward zero. Rounding to nearest
                        // after adding 0.5 would round a second time and shift the index
                        // on some lanes -- that cost 154 lookups and a 2-LSB diff.
                        __m256 tiF = _mm256_add_ps(
                            _mm256_mul_ps(v, _mm256_set1_ps((float)(kTFSize - 1))),
                            _mm256_set1_ps(0.5f));
                        __m256i tiI = _mm256_cvttps_epi32(tiF);
                        __m256i tiC = _mm256_min_epi32(
                            _mm256_max_epi32(tiI, _mm256_setzero_si256()),
                            _mm256_set1_epi32(kTFSize - 1));
                        __m256i idx = _mm256_slli_epi32(tiC, 2);
                        __m256 cr = _mm256_i32gather_ps(s.tf + 0, idx, 4);
                        __m256 cg = _mm256_i32gather_ps(s.tf + 1, idx, 4);
                        __m256 cb = _mm256_i32gather_ps(s.tf + 2, idx, 4);
                        __m256 ca = _mm256_i32gather_ps(s.tf + 3, idx, 4);

                        // Composite only the sampling lanes.
                        // NOTE: _mm256_set1_epi32(sampleMask) would replicate the WHOLE
                        // 32-bit mask into every lane, so every lane would compare as
                        // non-zero as soon as any lane was set. The mask must be built
                        // per lane from the individual bits.
                        float mf[LANES];
                        for (int l = 0; l < LANES; ++l) mf[l] = (sampleMask & (1 << l)) ? 1.f : 0.f;
                        __m256 smask = _mm256_cmp_ps(load8(mf), _mm256_setzero_ps(), _CMP_NEQ_OQ);
                        __m256 a = _mm256_and_ps(ca, smask);
                        __m256 contrib = _mm256_mul_ps(vT, a);
                        vR = _mm256_add_ps(vR, _mm256_mul_ps(contrib, cr));
                        vG = _mm256_add_ps(vG, _mm256_mul_ps(contrib, cg));
                        vB = _mm256_add_ps(vB, _mm256_mul_ps(contrib, cb));
                        vT = _mm256_mul_ps(vT, _mm256_sub_ps(_mm256_set1_ps(1.f), a));

                        lookups += (unsigned long long)popcount32((unsigned)sampleMask);
                        for (int l = 0; l < LANES; ++l) {
                            if (sampleMask & (1 << l)) addv[l] = s.dt;
                        }
                    }

                    vt = _mm256_add_ps(vt, load8(addv));
                }

                float rr[LANES], gg[LANES], bb[LANES];
                store8(rr, vR); store8(gg, vG); store8(bb, vB);
                for (int l = 0; l < LANES; ++l) {
                    const size_t o = ((size_t)y * cam.width + (xb + l)) * 3;
                    rgb[o + 0] = (uint8_t)(clampf(rr[l], 0.f, 1.f) * 255.f + 0.5f);
                    rgb[o + 1] = (uint8_t)(clampf(gg[l], 0.f, 1.f) * 255.f + 0.5f);
                    rgb[o + 2] = (uint8_t)(clampf(bb[l], 0.f, 1.f) * 255.f + 0.5f);
                }
            }
        }

        const auto t1c = std::chrono::high_resolution_clock::now();
        if (lookupsOut) *lookupsOut = lookups;
        return std::chrono::duration<double, std::milli>(t1c - t0c).count();
    };

    for (int w = 0; w < warmup; ++w) (void)renderOnce(nullptr);
    std::vector<double> msAll;
    unsigned long long lookups = 0;
    for (int rep = 0; rep < reps; ++rep) {
        unsigned long long lk = 0;
        msAll.push_back(renderOnce(&lk));
        lookups = lk;
    }
    std::vector<double> sorted = msAll;
    std::sort(sorted.begin(), sorted.end());
    const double ms = sorted[sorted.size() / 2];

    std::string msJson;
    char buf[32];
    for (size_t i = 0; i < msAll.size(); ++i) {
        std::snprintf(buf, sizeof(buf), "%s%.4f", i ? "," : "", msAll[i]);
        msJson += buf;
    }

    if (!writePPM(outPath, rgb, cam.width, cam.height)) {
        std::fprintf(stderr, "cannot write %s\n", outPath.c_str());
        return 1;
    }
    unsigned long long sum = 0;
    for (uint8_t b : rgb) sum += b;
    const double mtpl = (ms > 0.0 && lookups > 0) ? ((double)lookups / (ms * 1000.0)) : 0.0;

    std::printf("{\"backend\":\"simd\",\"ess\":\"%s\",\"n\":%d,\"width\":%d,\"height\":%d,"
                "\"samples\":%d,\"brick\":%d,\"dilate\":%d,\"warmup\":%d,\"reps\":%d,"
                "\"ms\":%.3f,\"ms_all\":[%s],\"lookups\":%llu,\"mtpl\":%.3f,"
                "\"sum\":%llu,\"out\":\"%s\"}\n",
                essName.c_str(), vol.n, cam.width, cam.height, samples, brickEdge, brickDilate,
                warmup, reps, ms, msJson.c_str(), lookups, mtpl, sum,
                jsonEscape(outPath).c_str());
    return 0;
}
