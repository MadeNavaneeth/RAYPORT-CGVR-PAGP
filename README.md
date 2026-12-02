# RayPort

RayPort is a PAGP Lab EL Phase 2 project that compares parallel implementations
of direct volume rendering. Each output pixel is produced by tracing a ray
through a 3D volume and combining samples along its path. Empty-space skipping
avoids samples in regions that cannot contribute to the image.

The project compares the rendered images, sample counts and execution times
across several implementations. Its contribution is a controlled comparison and
a reproducible implementation; brick skipping, octrees and distance maps are
established methods, not new algorithms invented for this project.

## Start here

| If you want to... | Open |
| --- | --- |
| Present the 15-slide faculty deck | [Faculty presentation](docs/presentations/RayPort_Faculty_Original_Font_Styles.pptx) |
| See the detailed literature-review deck | [Full Phase 2 presentation](docs/presentations/RayPort_PAGP_Lab_Phase_2.pptx) |
| Show images, graphs and measured results | [Interactive results page](docs/results/RayPort_Results.html) |
| Run the project | [Get started on Windows](#get-started-on-windows) |
| Understand the evidence and limitations | [Validation and reproduction notes](docs/VALIDATION.md) |

## Results and presentation

- [Interactive results page](docs/results/RayPort_Results.html)
- [Faculty presentation in the blue RVCE format (15 slides)](docs/presentations/RayPort_Faculty_Original_Font_Styles.pptx)
- [Full PAGP Lab EL Phase 2 presentation](docs/presentations/RayPort_PAGP_Lab_Phase_2.pptx)
- [Presentation guide and earlier versions](docs/presentations/README.md)
- [Validation and reproduction notes](docs/VALIDATION.md)
- [Findings and experiment log](docs/FINDINGS.md)
- [Literature index](docs/papers/) and [course syllabi](docs/course/)

To view the **results page**, clone or download the repository and open
`docs/results/RayPort_Results.html` in a browser. It is a self-contained offline
HTML file; GitHub's normal file view displays its source rather than running it.
No server or installation is needed to view the included results.

The page lets you:

1. Compare the dense and brick images and show a pixel-difference map.
2. Select two other PNG or JPEG images to compare locally in the browser.
3. Compare sample counts, CUDA and OpenACC timings, four CUDA modes and MPI
   scaling in graphs. Select a fill level to change the timing graphs.
4. Expand the tables beneath the graphs for the measured values and percentages.

The included image comparison is a CUDA demo at 15% nominal fill. The graphs
show **recorded experiments**, not the timing from a fresh one-run demo. Custom
images selected in the browser change the image comparison only; they do not
change the recorded graphs or save into the HTML file.

## Implementations

| Backend | Modes | Notes |
| --- | --- | --- |
| Scalar C++ CPU | Dense, brick, octree, distance map | Reference implementation |
| CUDA C++ | Dense, brick, octree, distance map | NVIDIA GPU |
| AVX2 C++ | Dense, brick | Vectorized CPU |
| Numba CUDA | Dense, brick | Python CUDA implementation |
| OpenACC C++ | Dense, brick | Tested on GCC host and GCC/NVIDIA GPU via WSL 2 |
| MPI Python | Dense | Image rows distributed among processes |

The different backends do not all include the same work in their timing. Read
[Validation](docs/VALIDATION.md) before comparing measurements between backends.

## What the recorded results show

- In the E20 WSL 2 test on an RTX 3070 Ti Laptop GPU, CUDA brick rendering took
  **0.282 ms** versus **0.466 ms** for CUDA dense at 15% nominal fill. At 60%,
  CUDA dense took **0.153 ms** versus **0.202 ms** for brick. These are median
  host-observed times over 30 measured runs after 10 warm-ups.
- In the separate E16 Windows CUDA-event test, the distance-map mode had the
  lowest median time of the four tested CUDA modes at all three fill levels.
  E16 and E20 use different timing methods and should not be directly compared.
- In the E18 single-machine MPI test, four processes took **961 ms** versus
  **2,203 ms** for one, a **2.29×** speed-up. This is a small test with five
  measured runs, not a multi-node result.

OpenACC GPU execution was verified using GCC NVPTX in WSL 2. The E20 CUDA and
OpenACC timings include different overheads: CUDA includes event operations and
OpenACC includes lookup reduction. Both exclude setup, volume transfers and
preprocessing. These results compare the tested implementations on **one GPU**;
they do not establish a general ranking of the programming models. The NVIDIA
HPC SDK compiler and a second GPU have not been validated. See
[Validation](docs/VALIDATION.md) for settings, image checks and source data.

## Get started on Windows

The commands below are run in PowerShell from the repository root. To obtain
the project first:

```powershell
git clone https://github.com/MadeNavaneeth/RAYPORT-CGVR-PAGP.git
cd RAYPORT-CGVR-PAGP
```

### Requirements

- Python and `pip`; the pinned Python dependencies are in `requirements.txt`.
- A C++17 compiler, NVIDIA CUDA Toolkit (`nvcc`), NVIDIA driver and CUDA-capable
  NVIDIA GPU for the live CUDA demo. `nvidia-smi` must be available on `PATH`.
- Visual Studio C++ build tools for the supplied Windows build script. By default
  it looks for Visual Studio Community 18 at
  `C:\Program Files\Microsoft Visual Studio\18\Community` and targets `sm_86`.
  Set `VS_ROOT` and `RAYPORT_ARCH` before running it to override those defaults.
- An AVX2-capable CPU for the SIMD executable. Numba, MPI and OpenACC have
  additional requirements listed below.

### Install, build and run the demo

```powershell
python -m pip install -r requirements.txt
cmd /c tools\build_local.bat
New-Item -ItemType Directory -Force data\vol, out | Out-Null
python data\procgen\gen_volume.py --n 128 --kind spheres --fill 0.15 --seed 1 --out data\vol\s128_f015.vol
powershell -ExecutionPolicy Bypass -File tools\demo_live.ps1
```

The build produces CPU, CUDA and SIMD executables in `build/`. The demo renders
dense and brick images, compares their pixels with zero tolerance, converts the
images to PNG, rebuilds the results HTML and opens it in the default browser. It
prints the image and HTML paths. The demo stops if the GPU temperature is at or
above 80°C or if the image comparison fails.

Run it again to refresh the images and HTML. The same seeded volume and camera
are used each time, so the images should look the same. If an older copy of the
page is open, refresh it. To run without opening a browser:

```powershell
powershell -ExecutionPolicy Bypass -File tools\demo_live.ps1 -NoBrowser
```

To rebuild the HTML from the existing demo PNGs without rendering again:

```powershell
python tools\build_results_page.py
```

The page builder embeds the two demo PNGs and the recorded E16, E18 and E20 CSV
data. It verifies the expected 15% demo volume. Running a new experiment does
not automatically replace the recorded data used by this builder; see
`tools/build_results_page.py` for the selected run IDs.

### CPU-only build with CMake

You can build the scalar reference without a CUDA toolkit. Install CMake 3.24 or
newer and a C++17 compiler, then run from the repository root:

```powershell
cmake -S . -B build/cpu-only -DRAYPORT_ENABLE_CUDA=OFF
cmake --build build/cpu-only --config Release
```

With a Visual Studio generator, the executable is normally
`build/cpu-only/Release/raycast_cpu.exe`. Single-configuration generators place
it directly in `build/cpu-only/`. This target does not build CUDA or SIMD.
To build CUDA with CMake, leave `RAYPORT_ENABLE_CUDA` enabled and set
`-DCMAKE_CUDA_ARCHITECTURES=75` (for example) for a different GPU.

On Linux or WSL, `bash tools/build_linux.sh` builds the CPU and, if `nvcc` is
available, the CUDA renderer. Set `RAYPORT_ARCH=sm_75` (or another supported
architecture) to select the CUDA target explicitly. The GPU smoke test runs
only when `data/vol/s128_f015.vol` exists.

## Run individual implementations

The examples below assume the Windows build and 15% volume from the setup above.
They write PPM files to `out/`. These are single-run examples, not benchmarks.

```powershell
# Scalar CPU reference
.\build\raycast_cpu.exe --volume data\vol\s128_f015.vol --out out\cpu.ppm --ess dense --width 256 --height 256 --samples 256

# CUDA with exact brick skipping
.\build\raycast_cuda.exe --volume data\vol\s128_f015.vol --out out\cuda_brick.ppm --ess brick --brick 8 --brick-dilate 1 --width 256 --height 256 --samples 256

# AVX2 CPU
.\build\raycast_simd.exe --volume data\vol\s128_f015.vol --out out\simd.ppm --ess dense --width 256 --height 256 --samples 256
```

CPU and CUDA also accept `--ess octree` and `--ess dm`; CPU, CUDA and SIMD accept
`--ess brick`. Use the same volume, image dimensions and sample setting when
comparing outputs. For a brick comparison, use `--brick 8 --brick-dilate 1`.

### Numba CUDA

Install the optional packages and use a compatible NVIDIA GPU and driver:

```powershell
python -m pip install numba numba-cuda
python kernels\numba\volume_numba.py --volume data\vol\s128_f015.vol --out out\numba.ppm --ess dense --width 256 --height 256 --samples 256
```

Use `--ess brick --brick 8 --brick-dilate 1` for its brick mode. Numba's first
launch includes compilation; the experiment harness records it separately.

### MPI

Install an MPI runtime with `mpiexec` on `PATH` and a compatible `mpi4py`:

```powershell
python -m pip install mpi4py
mpiexec -n 4 python kernels\mpi\volume_mpi.py --volume data\vol\s128_f015.vol --out out\mpi.ppm --width 128 --height 128 --samples 128
```

MPI currently supports dense rendering. Change `-n` to select the number of
processes; the example runs them on one machine.

### OpenACC

For a Windows **host** build, the supplied script expects MSYS2 UCRT64 GCC at
`C:\msys64\ucrt64\bin\g++.exe` (or pass `-Compiler` with its location):

```powershell
powershell -ExecutionPolicy Bypass -File tools\build_openacc.ps1
$env:PATH = 'C:\msys64\ucrt64\bin;' + $env:PATH
$env:ACC_DEVICE_TYPE = 'host'
.\build\raycast_openacc.exe --volume data\vol\s128_f015.vol --out out\openacc.ppm --ess dense --width 256 --height 256 --samples 256
```

This Windows build may run on the CPU only. For the tested NVIDIA GPU path, use
Ubuntu 24.04 in WSL 2 with GPU access, GCC 13, `gcc-13-offload-nvptx` and
`libgomp-plugin-nvptx1`. Follow the build and E20 commands in
[Validation](docs/VALIDATION.md#openacc-gpu-and-cuda-comparison) and confirm
that the renderer reports `device_kind=nvidia`. The supplied NVIDIA `nvc++`
build script is untested.

## Compare outputs and run tests

```powershell
# Compare two same-size PPM files, permitting one 8-bit level per channel
python analysis\imgdiff.py out\cpu.ppm out\cuda_brick.ppm --tol 1

# Unit and integration checks; optional backends may be skipped if unavailable
python -m unittest discover -s tests -v
```

For an exact dense-versus-skipping check within the same backend, use matching
render settings and `--tol 0`. CPU-versus-CUDA checks allow one 8-bit level.

## Reproduce the recorded experiments

Generate the three E16/E20 input volumes using the same seeds and volume types:

```powershell
New-Item -ItemType Directory -Force data\vol | Out-Null
python data\procgen\gen_volume.py --n 128 --kind spheres --fill 0.05 --seed 1 --out data\vol\s128_f005.vol
python data\procgen\gen_volume.py --n 128 --kind spheres --fill 0.15 --seed 1 --out data\vol\s128_f015.vol
python data\procgen\gen_volume.py --n 128 --kind lattice --fill 0.60 --seed 2 --out data\vol\s128_f060.vol
```

Build the required backends and install optional dependencies before running the
relevant experiment. E16 compares the four CPU/CUDA modes; E17 checks all six
backends, including Windows OpenACC host; E18 tests MPI at different rank counts:

```powershell
python analysis\bench.py --matrix spec\validation_matrix.json --exp E16_matched_ess --cooldown 0.2
python analysis\bench.py --matrix spec\validation_matrix.json --exp E17_backend_validation --openacc-device host --openacc-runtime-dir C:\msys64\ucrt64\bin --mpi-ranks 2
python analysis\bench.py --matrix spec\validation_matrix.json --exp E18_mpi_scaling --mpi-ranks 1
python analysis\bench.py --matrix spec\validation_matrix.json --exp E18_mpi_scaling --mpi-ranks 2
python analysis\bench.py --matrix spec\validation_matrix.json --exp E18_mpi_scaling --mpi-ranks 4
```

E20 requires the WSL 2 GPU setup described above. Results and manifests are
written to timestamped directories in `experiments/`; see
[Validation](docs/VALIDATION.md) for measurement scope and full prerequisites.
GPU runs require readable temperature telemetry unless explicitly forced. The
harness checks image correctness and, where configured, lookup counts. Review
[excluded runs](spec/EXCLUDED.txt) before analyzing results.

## Repository layout

| Path | Contents |
| --- | --- |
| `kernels/` | CPU, CUDA, SIMD, Numba, OpenACC and MPI renderers |
| `data/procgen/` | Seeded synthetic volume generator |
| `analysis/` | Experiment harness, image comparison and analysis tools |
| `tools/` | Build scripts, live demo and results-page generator |
| `tests/` | Unit and backend integration tests |
| `spec/` | Kernel contract, experiment matrices and exclusions |
| `experiments/` | Recorded CSV results and run manifests |
| `docs/results/` | Offline interactive results page |
| `docs/presentations/` | Two presentation-ready decks; earlier versions are in `archive/` |
| `docs/VALIDATION.md` | Implementation coverage and reproduction steps |
| `docs/FINDINGS.md` | Results log and corrections |
| `docs/paper/`, `docs/planning/` | Draft manuscript and historical planning |

Build products, generated volumes and rendered output files are excluded from
Git; regenerate them with the commands above. The draft manuscript and planning
documents may contain older proposals or unverified claims. Use the validation
notes, findings and source code for the current state.

## Team

Yuva T, Sanvi H S and Yadamreddy Navaneeth, RV College of Engineering.
