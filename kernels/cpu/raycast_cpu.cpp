// RayPort — CPU reference backend (rung 8 in the implementation matrix).
// Single-threaded on purpose: it is the correctness oracle and the scalar
// baseline, not a competitor to the GPU.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../common/raycast_kernel.hpp"
#include "../common/volume.hpp"

using namespace rayport;

static void usage() {
    std::fprintf(stderr,
        "raycast_cpu --volume V.vol [--out out.ppm] [--ess dense|brick|octree|dm]\n"
        "            [--width 512] [--height 512] [--samples 512] [--brick 8]\n"
        "            [--fov 45] [--yaw 0] [--pitch 20] [--dist 3] [--reps 1]\n");
}

static int essFromName(const std::string& s) {
    if (s == "dense")  return ESS_DENSE;
    if (s == "brick")  return ESS_BRICK;
    if (s == "octree") return ESS_OCTREE;
    if (s == "dm")     return ESS_DISTMAP;
    std::fprintf(stderr, "unknown --ess '%s'\n", s.c_str());
    std::exit(2);
}

int main(int argc, char** argv) {
    std::string volPath, outPath = "cpu.ppm", essName = "dense";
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
        else { usage(); return 2; }
    }
    if (volPath.empty()) { usage(); return 2; }

    Volume vol;
    std::string err;
    if (!loadVolume(volPath, vol, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    vol.buildBricks(brickEdge, brickDilate);

    const int essMode = essFromName(essName);
    if (essMode == ESS_DISTMAP) {
        vol.buildDistMap(brickDilate > 0 ? brickDilate : 1);
    }
    if (essMode == ESS_OCTREE) {
        vol.buildOctree(brickDilate > 0 ? brickDilate : 1);
    }


    // Camera placement: orbit around the volume centre.
    const float cy = std::cos(pitch * 3.14159265f / 180.f);
    const float sy = std::sin(pitch * 3.14159265f / 180.f);
    const float yr = yaw * 3.14159265f / 180.f;
    cam.pos    = {0.5f + std::sin(yr) * cy * dist, 0.5f + sy * dist, 0.5f + std::cos(yr) * cy * dist};
    cam.target = {0.5f, 0.5f, 0.5f};

    float tf[kTFSize * 4];
    makeGrayscaleTF(tf);

    Scene scene;
    scene.vol      = vol.view();
    scene.tf       = tf;
    scene.cam      = cam;
    scene.dt       = 1.f / (float)samples;
    scene.essMode  = essMode;

    std::vector<uint8_t> rgb((size_t)cam.width * cam.height * 3);

    auto renderOnce = [&](unsigned long long* lookupsOut) -> double {
        const auto t0 = std::chrono::high_resolution_clock::now();
        unsigned long long lookups = 0;
        for (int y = 0; y < cam.height; ++y)
            for (int x = 0; x < cam.width; ++x) {
                float ox, oy, oz, dx, dy, dz, c[3];
                int ns = 0;
                cameraRay(cam, x, y, ox, oy, oz, dx, dy, dz);
                shadeRay(scene, ox, oy, oz, dx, dy, dz, c, &ns);
                lookups += (unsigned long long)ns;
                const size_t o = ((size_t)y * cam.width + x) * 3;
                rgb[o + 0] = (uint8_t)(c[0] * 255.f + 0.5f);
                rgb[o + 1] = (uint8_t)(c[1] * 255.f + 0.5f);
                rgb[o + 2] = (uint8_t)(c[2] * 255.f + 0.5f);
            }
        const auto t1 = std::chrono::high_resolution_clock::now();
        if (lookupsOut) *lookupsOut = lookups;
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    // Warm-up renders are NOT recorded. They absorb cache fill and the clock ramp --
    // omitting this is exactly what produced our retracted day-1 measurement
    // (docs/FINDINGS.md F3a). spec/effort_metric.md 4.4 requires it.
    for (int w = 0; w < warmup; ++w) (void)renderOnce(nullptr);

    std::vector<double> msAll;
    unsigned long long lookups = 0;
    msAll.reserve((size_t)reps);
    for (int rep = 0; rep < reps; ++rep) {
        unsigned long long lk = 0;
        msAll.push_back(renderOnce(&lk));
        lookups = lk;   // deterministic per configuration
    }

    // Report every rep, not just the last: analysis/bench.py needs the distribution
    // to compute median and IQR, and a single number cannot be audited.
    std::vector<double> sortedMs = msAll;
    std::sort(sortedMs.begin(), sortedMs.end());
    const double ms = sortedMs[sortedMs.size() / 2];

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

    // One JSON line per run — analysis/bench.py consumes exactly this.
    // MTPL/s = million trilinear lookups per second. This is the counter-free
    // throughput metric: ncu cannot run here (GPU counters need elevation).
    const double mtpl = (ms > 0.0 && lookups > 0)
                            ? ((double)lookups / (ms * 1000.0))
                            : 0.0;

    std::printf("{\"backend\":\"cpu\",\"ess\":\"%s\",\"n\":%d,\"width\":%d,\"height\":%d,"
                "\"samples\":%d,\"brick\":%d,\"dilate\":%d,\"warmup\":%d,\"reps\":%d,"
                "\"ms\":%.3f,\"ms_all\":[%s],\"lookups\":%llu,\"mtpl\":%.3f,"
                "\"sum\":%llu,\"out\":\"%s\"}\n",
                essName.c_str(), vol.n, cam.width, cam.height, samples, brickEdge, brickDilate,
                warmup, reps, ms, msJson.c_str(), lookups, mtpl, sum,
                jsonEscape(outPath).c_str());
    return 0;
}
