# Implementation and validation notes

RayPort compares ways to render the same volume and ways to skip empty space. Its
contribution is a controlled comparison and a reproducible implementation, not a
claim that brick skipping, octrees or distance maps are newly invented algorithms.

| Implementation | Supported modes | Validation performed |
| --- | --- | --- |
| Scalar C++ | dense, brick, octree, distance map | E16 and E17 |
| CUDA C++ | dense, brick, octree, distance map | E16 and E17, RTX 3070 Ti Laptop GPU |
| AVX2 C++ | dense, brick | E17 |
| Numba CUDA | dense, brick | E17, same GPU |
| OpenACC C++ | dense, brick | E17 on GCC's CPU host; E19 and E20 on NVIDIA GPU via GCC / WSL 2 |
| MPI Python | dense | E17 with 2 ranks; E18 with 1, 2 and 4 ranks |

OpenACC has its own ray-marching loop and shares volume loading and brick-mask
preprocessing with the C++ implementation. Numba now uses explicit single-precision
ray calculations and records first-launch compilation separately from steady-state
CUDA event timings. MPI uses typed image gathering and reports maximum-rank render,
gather and lookup-reduction time, excluding volume loading and broadcast. These
timing scopes are different, so cross-language timing ratios are not a fair measure
of programming model alone.

## OpenACC GPU and CUDA comparison

E20 ran on the same RTX 3070 Ti Laptop GPU and WSL 2 Ubuntu environment. OpenACC
used GCC 13.3's NVPTX offload; CUDA used nvcc 12.9. The matrix used the same three
128³ volumes, 512×512 output, 256 samples, 8³ bricks with one-voxel dilation,
10 warm-ups and 30 measured runs. Median host-observed iteration times in ms:

| Nominal fill | CUDA dense | OpenACC dense | CUDA brick | OpenACC brick |
| --- | ---: | ---: | ---: | ---: |
| 0.05 | 0.488 | 1.453 | 0.257 | 1.229 |
| 0.15 | 0.466 | 1.279 | 0.282 | 1.091 |
| 0.60 | 0.153 | 0.792 | 0.202 | 0.907 |

OpenACC reported `device_kind=nvidia`. Within each GPU backend, brick output
matched its dense image exactly. All CPU/GPU comparisons stayed within one 8-bit
level, and measured lookup counts passed the work-equivalence check. These are
elapsed times around launch and synchronization, excluding initialization, volume
transfer and preprocessing. CUDA timing includes its event operations; OpenACC
also includes its lookup reduction. Different compiler implementations and
reduction methods affect the result, so these figures are a comparison of these
implementations, not a general ranking of CUDA and OpenACC. GPU clocks were not
locked and the experiment covers one GPU. The NVIDIA HPC SDK compiler is untested.
See [E20 results](../experiments/20261201T035738Z/results.csv) and
[manifest](../experiments/20261201T035738Z/manifest.json), and the earlier
[E19 results](../experiments/20261201T035522Z/results.csv).
E19's OpenACC `timing_scope` field says "renderer kernel", but those values are
host-observed launch, wait and reduction times. In E20, the CUDA `demand_gbps`
and `pct_peak` fields still use CUDA event timings, not the host-observed times
shown in the table.

For the tested GCC build, install `g++-13`, `gcc-13-offload-nvptx`, and
`libgomp-plugin-nvptx1` in an Ubuntu 24.04 WSL 2 instance with NVIDIA GPU access.
Run `bash tools/build_openacc_gcc.sh`, compile the CPU and CUDA binaries, then run:

```bash
export LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PATH=/usr/lib/wsl/lib:$PATH
python3 analysis/bench.py --matrix spec/validation_matrix.json --exp E20_gpu_models --openacc-device nvidia --cooldown 0.2
```

The GCC script disables control-flow and stack-protector instrumentation because
the tested Ubuntu GCC NVPTX offload otherwise failed to compile or link device code.
The separately provided NVIDIA `nvc++` build remains untested.

## Matched skipping experiment

E16 used 128³ synthetic volumes, a 512×512 image, 256 samples, 8³ bricks with
one-voxel dilation, 10 warm-ups and 30 measurements. Median CUDA kernel times
(milliseconds) on the RTX 3070 Ti Laptop GPU were:

| Nominal fill | Dense | Brick | Octree | Distance map |
| --- | ---: | ---: | ---: | ---: |
| 0.05 | 0.413 | 0.235 | 0.532 | 0.189 |
| 0.15 | 0.395 | 0.254 | 0.493 | 0.175 |
| 0.60 | 0.126 | 0.178 | 0.149 | 0.104 |

Every skipping image matched its backend's dense image exactly; CPU and CUDA
images differed by at most one 8-bit level. These are kernel times, not end-to-end
times: preprocessing, transfers and setup are excluded. The GPU was idle before
the run, clocks were not locked, and before/after clock snapshots do not show the
clock during each kernel. Temperatures measured between configurations remained
below the 80°C gate; this is not a direct measurement of throttling. The high-fill
case can terminate rays early, so it is not expected to scale simply with fill.
See [E16 results](../experiments/20261201T034329Z/results.csv) and its
[manifest](../experiments/20261201T034329Z/manifest.json).

E17 is a small correctness check across all six implementations at 64×64 and
128 samples on the 0.05 and 0.60 volumes. It checks image differences and sample
lookup counts; it is not a performance study. An earlier Numba brick run performed
two extra lookups due to precision differences; it is explicitly excluded, and the
float32 correction was validated in a subsequent run.
The final run is [E17 results](../experiments/20261201T034458Z/results.csv), with
its [manifest](../experiments/20261201T034458Z/manifest.json).

## MPI scaling experiment

E18 used the 0.15 volume, a 128×128 image, 128 samples, one warm-up and five
measurements. The MPI median was 2203 ms with one rank, 1146 ms with two and
961 ms with four (about 1.92× and 2.29× relative to one rank). All three images
matched the scalar CPU image exactly. This is a small single-machine experiment,
not a multi-node result, and five measurements are insufficient for a broad scaling
claim. Runs: [1 rank](../experiments/20261201T034424Z/results.csv),
[2 ranks](../experiments/20261201T034437Z/results.csv),
[4 ranks](../experiments/20261201T034445Z/results.csv).

## Reproduce on Windows

Build the CPU, CUDA and SIMD binaries with `tools/build_local.bat` as described in
the README. Install the optional `numba`, `numba-cuda`, and `mpi4py` packages and
an MPI runtime for Numba/MPI; the existing generated 128³ volumes are also needed.
Generate the 0.05, 0.15 and 0.60 volumes using the procedural generator and the
settings in `spec/run_matrix.json`. The OpenACC host build used MSYS2 UCRT64 GCC:

```powershell
powershell -ExecutionPolicy Bypass -File tools\build_openacc.ps1
python -m unittest discover -s tests -v
python analysis\bench.py --matrix spec\validation_matrix.json --exp E16_matched_ess --cooldown 0.2
python analysis\bench.py --matrix spec\validation_matrix.json --exp E17_backend_validation --openacc-device host --openacc-runtime-dir C:\msys64\ucrt64\bin --mpi-ranks 2
python analysis\bench.py --matrix spec\validation_matrix.json --exp E18_mpi_scaling --mpi-ranks 1
python analysis\bench.py --matrix spec\validation_matrix.json --exp E18_mpi_scaling --mpi-ranks 2
python analysis\bench.py --matrix spec\validation_matrix.json --exp E18_mpi_scaling --mpi-ranks 4
```

The harness fails an experiment when the renderer fails, an image check fails, or
the specified work-equivalence check fails. GPU runs require readable temperature
telemetry unless explicitly forced. Manifests record the arguments, dirty Git state
and SHA-256 hashes of the source and available renderer binaries. The separate
NVIDIA HPC SDK OpenACC build script is untested; verify `device_kind` and image
equality on new hardware before reporting results.
