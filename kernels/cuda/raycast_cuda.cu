// RayPort — CUDA backend (rungs 1-3 in the implementation matrix).
// Includes the SAME raycast_kernel.hpp as the CPU reference, so any output
// difference is purely numerical/compiler, never a second implementation of
// the maths. Preserving that property is what makes contribution #1 credible.
#include <cuda_runtime.h>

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
        "raycast_cuda --volume V.vol [--out out.ppm] [--ess dense|brick|octree|dm]\n"
        "             [--width 512] [--height 512] [--samples 512] [--brick 8]\n"
        "             [--fov 45] [--yaw 0] [--pitch 20] [--dist 3]\n"
        "             [--reps 1] [--blockx 16] [--blocky 16]\n");
}

static int essFromName(const std::string& s) {
    if (s == "dense")  return ESS_DENSE;
    if (s == "brick")  return ESS_BRICK;
    if (s == "octree") return ESS_OCTREE;
    if (s == "dm")     return ESS_DISTMAP;
    std::fprintf(stderr, "unknown --ess '%s'\n", s.c_str());
    std::exit(2);
}

__global__ void renderKernel(Scene scene, uint8_t* out, unsigned long long* lookupsAcc) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= scene.cam.width || y >= scene.cam.height) return;

    float ox, oy, oz, dx, dy, dz, c[3];
    int ns = 0;
    cameraRay(scene.cam, x, y, ox, oy, oz, dx, dy, dz);
    shadeRay(scene, ox, oy, oz, dx, dy, dz, c, &ns);
    if (lookupsAcc && ns > 0) atomicAdd(lookupsAcc, (unsigned long long)ns);

    const size_t o = ((size_t)y * scene.cam.width + x) * 3;
    out[o + 0] = (uint8_t)(c[0] * 255.f + 0.5f);
    out[o + 1] = (uint8_t)(c[1] * 255.f + 0.5f);
    out[o + 2] = (uint8_t)(c[2] * 255.f + 0.5f);
}

#define CUDA_CHECK(x)                                                              \
    do {                                                                           \
        const cudaError_t e_ = (x);                                                \
        if (e_ != cudaSuccess) {                                                   \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                       \
                         cudaGetErrorString(e_), __FILE__, __LINE__);              \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

int main(int argc, char** argv) {
    std::string volPath, outPath = "cuda.ppm", essName = "dense";
    Camera cam;
    cam.width = cam.height = 512;
    int samples = 512, brickEdge = 8, reps = 1, bx = 16, by = 16, brickDilate = 0, warmup = 0;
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
        else if (a == "--blockx")  bx     = std::stoi(val("--blockx"));
        else if (a == "--blocky")  by     = std::stoi(val("--blocky"));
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


    const float cy = std::cos(pitch * 3.14159265f / 180.f);
    const float sy = std::sin(pitch * 3.14159265f / 180.f);
    const float yr = yaw * 3.14159265f / 180.f;
    cam.pos    = {0.5f + std::sin(yr) * cy * dist, 0.5f + sy * dist, 0.5f + std::cos(yr) * cy * dist};
    cam.target = {0.5f, 0.5f, 0.5f};

    float tfHost[kTFSize * 4];
    makeGrayscaleTF(tfHost);

    // --- device buffers
    uint8_t* dData = nullptr;
    uint8_t* dBrick = nullptr;
    float*   dTF = nullptr;
    uint8_t* dOut = nullptr;
    CUDA_CHECK(cudaMalloc(&dData, vol.data.size()));
    CUDA_CHECK(cudaMemcpy(dData, vol.data.data(), vol.data.size(), cudaMemcpyHostToDevice));
    if (!vol.brickMax.empty()) {
        CUDA_CHECK(cudaMalloc(&dBrick, vol.brickMax.size()));
        CUDA_CHECK(cudaMemcpy(dBrick, vol.brickMax.data(), vol.brickMax.size(), cudaMemcpyHostToDevice));
    }
    float* dDist = nullptr;
    if (!vol.dist.empty()) {
        CUDA_CHECK(cudaMalloc(&dDist, vol.dist.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dDist, vol.dist.data(), vol.dist.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    uint8_t* dOct = nullptr;
    if (!vol.octMax.empty()) {
        CUDA_CHECK(cudaMalloc(&dOct, vol.octMax.size()));
        CUDA_CHECK(cudaMemcpy(dOct, vol.octMax.data(), vol.octMax.size(), cudaMemcpyHostToDevice));
    }
    uint8_t* dSub = nullptr;
    if (!vol.subMax.empty()) {
        CUDA_CHECK(cudaMalloc(&dSub, vol.subMax.size()));
        CUDA_CHECK(cudaMemcpy(dSub, vol.subMax.data(), vol.subMax.size(), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMalloc(&dTF, sizeof(tfHost)));
    CUDA_CHECK(cudaMemcpy(dTF, tfHost, sizeof(tfHost), cudaMemcpyHostToDevice));
    const size_t outBytes = (size_t)cam.width * cam.height * 3;
    CUDA_CHECK(cudaMalloc(&dOut, outBytes));
    CUDA_CHECK(cudaMemset(dOut, 0, outBytes));

    Scene scene;
    scene.vol      = vol.view();
    scene.vol.data     = dData;
    scene.vol.brickMax = dBrick;
    scene.vol.dist     = dDist;
    scene.vol.octMax   = dOct;
    scene.vol.subMax   = dSub;
    scene.tf       = dTF;
    scene.cam      = cam;
    scene.dt       = 1.f / (float)samples;
    scene.essMode  = essMode;

    const dim3 block(bx, by);
    const dim3 grid((cam.width + bx - 1) / bx, (cam.height + by - 1) / by);

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    float ms = 0.f;
    unsigned long long* dLookups = nullptr;
    CUDA_CHECK(cudaMalloc(&dLookups, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(dLookups, 0, sizeof(unsigned long long)));

    auto renderOnce = [&](double* hostMs = nullptr) -> float {
        const auto hostStart = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaEventRecord(ev0));
        renderKernel<<<grid, block>>>(scene, dOut, dLookups);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        const auto hostEnd = std::chrono::steady_clock::now();
        if (hostMs) *hostMs = std::chrono::duration<double, std::milli>(hostEnd - hostStart).count();
        float m = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&m, ev0, ev1));
        CUDA_CHECK(cudaGetLastError());
        return m;
    };

    // Warm-up launches are NOT recorded: they absorb module load and the clock ramp.
    // Omitting this is what produced our retracted day-1 measurement (FINDINGS F3a).
    for (int w = 0; w < warmup; ++w) (void)renderOnce();

    // Reset the lookup counter AFTER warm-up. It otherwise accumulates over
    // warmup+reps launches while the divisor is reps, inflating the work figure by
    // (warmup+reps)/reps -- which is exactly the 4/3 discrepancy the cross-backend
    // check caught between this counter and the CPU's.
    CUDA_CHECK(cudaMemset(dLookups, 0, sizeof(unsigned long long)));

    std::vector<double> msAll, hostMsAll;
    msAll.reserve((size_t)reps);
    hostMsAll.reserve((size_t)reps);
    for (int rep = 0; rep < reps; ++rep) {
        double hostMs = 0.0;
        msAll.push_back((double)renderOnce(&hostMs));
        hostMsAll.push_back(hostMs);
    }

    std::vector<double> sortedMs = msAll;
    std::sort(sortedMs.begin(), sortedMs.end());
    ms = (float)sortedMs[sortedMs.size() / 2];

    std::string msJson, hostMsJson;
    char buf[32];
    for (size_t i = 0; i < msAll.size(); ++i) {
        std::snprintf(buf, sizeof(buf), "%s%.4f", i ? "," : "", msAll[i]);
        msJson += buf;
        std::snprintf(buf, sizeof(buf), "%s%.6f", i ? "," : "", hostMsAll[i]);
        hostMsJson += buf;
    }

    std::vector<uint8_t> rgb(outBytes);
    CUDA_CHECK(cudaMemcpy(rgb.data(), dOut, outBytes, cudaMemcpyDeviceToHost));

    // The kernel accumulates lookups with one atomicAdd per thread, so the counter
    // persists across reps. Divide by reps to recover a per-frame figure.
    unsigned long long lookupsTotal = 0;
    CUDA_CHECK(cudaMemcpy(&lookupsTotal, dLookups, sizeof(lookupsTotal),
                          cudaMemcpyDeviceToHost));
    const unsigned long long lookups = reps > 0 ? lookupsTotal / (unsigned long long)reps : 0;
    if (!writePPM(outPath, rgb, cam.width, cam.height)) {
        std::fprintf(stderr, "cannot write %s\n", outPath.c_str());
        return 1;
    }

    unsigned long long sum = 0;
    for (uint8_t b : rgb) sum += b;

    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

    const double mtpl = (ms > 0.f && lookups > 0)
                            ? ((double)lookups / ((double)ms * 1000.0))
                            : 0.0;

    // Device facts, so the roofline is reproducible rather than quoted from a blog
    // post. CUDA 13 removed cudaDeviceProp::memoryClockRate, so peak bandwidth is
    // MEASURED here with a device-to-device copy (counted as one read + one write).
    // A measured peak is more defensible in a paper than a spec-sheet number anyway.
    const double l2Mb = (double)prop.l2CacheSize / (1024.0 * 1024.0);
    double peakGbps = 0.0;
    {
        const size_t bwBytes = 128ull * 1024 * 1024;
        void* sa = nullptr;
        void* sb = nullptr;
        if (cudaMalloc(&sa, bwBytes) == cudaSuccess &&
            cudaMalloc(&sb, bwBytes) == cudaSuccess) {
            cudaMemset(sa, 1, bwBytes);
            for (int i = 0; i < 5; ++i) {
                cudaEventRecord(ev0);
                cudaMemcpy(sb, sa, bwBytes, cudaMemcpyDeviceToDevice);
                cudaEventRecord(ev1);
                cudaEventSynchronize(ev1);
                float m = 0.f;
                cudaEventElapsedTime(&m, ev0, ev1);
                if (m > 0.f) {
                    const double gbps = (2.0 * (double)bwBytes) / ((double)m * 1e-3) / 1e9;
                    if (gbps > peakGbps) peakGbps = gbps;   // best observed = closest to peak
                }
            }
            cudaFree(sa);
            cudaFree(sb);
        }
    }
    const double demandGbps = (lookups > 0)
                                  ? ((double)lookups * 8.0) / ((double)ms * 1e-3) / 1e9
                                  : 0.0;

    std::printf("{\"backend\":\"cuda\",\"device\":\"%s\",\"sm\":\"%d.%d\",\"ess\":\"%s\","
                "\"n\":%d,\"width\":%d,\"height\":%d,\"samples\":%d,\"brick\":%d,\"dilate\":%d,"
                "\"warmup\":%d,\"reps\":%d,\"block\":\"%dx%d\","
                "\"l2_mb\":%.2f,\"sm_count\":%d,\"peak_gbps\":%.1f,"
                "\"volume_mb\":%.2f,\"demand_gbps\":%.2f,\"pct_peak\":%.2f,"
                "\"ms\":%.3f,\"ms_all\":[%s],\"host_ms_all\":[%s],\"lookups\":%llu,\"mtpl\":%.3f,"
                "\"sum\":%llu,\"out\":\"%s\"}\n",
                prop.name, prop.major, prop.minor, essName.c_str(),
                vol.n, cam.width, cam.height, samples, brickEdge, brickDilate,
                warmup, reps, by, bx,
                l2Mb, prop.multiProcessorCount, peakGbps,
                (double)vol.data.size() / (1024.0 * 1024.0), demandGbps,
                peakGbps > 0.0 ? (100.0 * demandGbps / peakGbps) : 0.0,
                ms, msJson.c_str(), hostMsJson.c_str(), lookups, mtpl, sum,
                jsonEscape(outPath).c_str());

    cudaFree(dData); cudaFree(dBrick); cudaFree(dTF); cudaFree(dOut);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    return 0;
}
