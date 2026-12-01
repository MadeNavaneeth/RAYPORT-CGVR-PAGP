# RayPort

RayPort is a Parallel Architecture and GPU Programming lab project that studies
empty-space skipping in direct volume rendering. A ray is traced for every output
pixel. The renderer compares sampling the full ray with skipping regions that cannot
contribute to the image.

The project includes a scalar CPU reference, CUDA, AVX2, Numba CUDA, MPI and an
independent OpenACC implementation. CUDA and CPU support dense, brick, octree and
distance-map modes; OpenACC and Numba support dense and brick; MPI supports dense.
OpenACC has been tested on both the CPU host and NVIDIA GPU using GCC in WSL 2. The checks and
performance measurements have different scopes; see [Validation](docs/VALIDATION.md).

## Presentation

- [PAGP Lab EL Phase 2 presentation](docs/presentations/RayPort_PAGP_Lab_Phase_2.pptx)
- [Interactive results page](docs/results/RayPort_Results.html)
- [Earlier presentation versions](docs/presentations/archive/)
- [PAGP and CGVR syllabi](docs/course/)

The presentation includes the latest implementation and measurements described in
[Validation](docs/VALIDATION.md).

## What the project shows

On the recorded RTX 3070 Ti Laptop GPU experiment, exact brick skipping was **2.65×**
faster than dense CUDA rendering for the 0.05 fill case, and **0.64×** as fast for
the 0.60 fill case. This comparison used a 128³ volume, 512² output, 512 samples,
8³ bricks, one-voxel dilation, 10 warm-ups and 30 measured runs. The values are
configuration-specific; see F3 in [Findings](docs/FINDINGS.md).

The tested brick implementation preserves the dense output by keeping the same
sample phase and using a conservative occupancy mask. CPU versus CUDA comparisons
use a declared one-level tolerance; exact dense-versus-skipping comparisons are
within the same backend. See F1 and F4 in [Findings](docs/FINDINGS.md).

Results are currently limited to one measured GPU. A matched experiment now compares
all four skipping modes, and a separate small test checks all six implementations.
Testing with NVIDIA's OpenACC compiler and on a second GPU remains open. Recorded CSV results and manifests
are in `experiments/`; rendered images and generated volumes are excluded from Git.
See [excluded runs](spec/EXCLUDED.txt) before analyzing the logs.

## Build and run on Windows

Prerequisites: Python, a C++17 compiler, NVIDIA CUDA Toolkit and an NVIDIA GPU.
The fallback build script expects Visual Studio Community 18 at the location
specified in `tools/build_local.bat`; change that path if your installation differs.
It targets `sm_86` by default. The provided CMake configuration is another build
route, though the experiment scripts expect executables in `build/`.

From the repository root in PowerShell:

```powershell
python -m pip install -r requirements.txt
cmd /c tools\build_local.bat
New-Item -ItemType Directory -Force data\vol | Out-Null
python data\procgen\gen_volume.py --n 128 --kind spheres --fill 0.15 --seed 1 --out data\vol\s128_f015.vol
powershell -ExecutionPolicy Bypass -File tools\demo_live.ps1
```

The demo renders dense and brick images, compares their pixels with zero tolerance,
and opens the offline results page. It is a correctness demonstration; the page's
timings are the previously recorded experiment, not the one-run demo. Pass
`-NoBrowser` to the script when running without a browser. For benchmark
protocol and logged results, consult [Findings](docs/FINDINGS.md) and
[the experiment configuration](spec/run_matrix.json). The Linux build script is
provided for further testing and is not verified on Linux in this repository.

## Repository layout

| Path | Contents |
| --- | --- |
| `kernels/` | Shared ray marcher and CPU, CUDA, SIMD, MPI and Numba implementations |
| `analysis/` | Experiment harness, image comparison, modeling and figures |
| `data/procgen/` | Seeded synthetic volume generator |
| `experiments/` | Recorded result tables and run manifests |
| `spec/` | Kernel contract, experiment matrix and exclusions |
| `docs/FINDINGS.md` | Results log and corrections |
| `docs/VALIDATION.md` | Implementation coverage, new measurements and reproduction steps |
| `docs/presentations/` | Current and earlier slide decks |
| `docs/papers/` | Literature index with links to original papers |
| `docs/paper/` | Draft manuscript and bibliography, not submission-ready |
| `docs/planning/` | Historical project planning and survey drafts |

The planning documents and manuscript contain older proposals or unverified claims.
Use the findings log and source code for the current state. Third-party paper PDFs,
build products, generated volumes and render outputs are not tracked in Git.

## Team

Yuva T, Sanvi H S and Yadamreddy Navaneeth, RV College of Engineering.
