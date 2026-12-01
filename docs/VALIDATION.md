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
| OpenACC C++ | dense, brick | E17 on GCC's CPU host device; GPU offload is unverified |
| MPI Python | dense | E17 with 2 ranks; E18 with 1, 2 and 4 ranks |

OpenACC has its own ray-marching loop and shares volume loading and brick-mask
preprocessing with the C++ implementation. Numba now uses explicit single-precision
ray calculations and records first-launch compilation separately from steady-state
CUDA event timings. MPI uses typed image gathering and reports maximum-rank render,
gather and lookup-reduction time, excluding volume loading and broadcast. These
timing scopes are different, so cross-language timing ratios are not a fair measure
of programming model alone.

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
and SHA-256 hashes of the source and available renderer binaries. The Linux NVIDIA
OpenACC build script is provided, but has not been compiled or tested here; verify
`device_kind` and image equality on that hardware before reporting GPU results.
