# PAGP + CGVR — Project Ideas with Real Building Blocks

**For:** Semester VII Main EL — Theory EL presentation ("prepare and present your work based on a research paper / competitive study paper / end-semester research work / other relevant technical or academic paper")

**Courses covered:** CS372IA *Parallel Architecture and GPU Programming* (PAGP) · CS373IA *Computer Graphics and Virtual Reality* (CGVR)

**Date of repo verification:** 18 Nov 2026 — every repo below was checked live against the GitHub API (stars, last push, existence).

> **⚠️ UPDATE (same day).** Hardware and goal were confirmed after this was written: RTX 3070 Ti 8 GB laptop + **Meta Quest 3**, 3 students, aiming for a **Q1 journal submission**. A novelty check on arXiv then closed two of these ideas: **Idea B (SplatLab)** is defeated by VRSplat (I3D'25, co-authored by 3DGS's own first author), A3FR (ICS'25), VR-Splatting and PowerGS; and **Idea E (OctreeVR)** is close to Super-Gaussian (IEEE VIS'26). Quest 3 also has **no eye tracking**, so gaze-foveated rendering is off the table.
> **The live recommendation is now in [Project_Spec_RayPort.md](Project_Spec_RayPort.md).** Keep this document for the EL slide skeleton (§8), the environment table (§7) and the licence audit (§6) — those still stand.

---

## 0. Read this first — the shape of the assignment

Both courses are **L:T:P = 3:0:1** with **CIE 100+50** and **SEE 100+50**. That `+50` twice is the practical/lab component (30 practical hours). So the EL is not "a slide deck about a PDF":

| What you submit | Why it exists | Weight |
|---|---|---|
| A **working artifact** (repo + demo) | the 30 practical hours + 50 lab marks in CIE | must exist |
| A **paper-shaped writeup** | the "based on a paper" requirement | must be defensible |
| A **presentation** (~15–18 min, ~15 slides) | the Theory EL itself | graded live |

A project that only produces slides loses the lab marks. A project that only produces code has nothing to present. **The winning shape is the same in all six ideas below: one artifact that emits measurements + one paper that explains them + one demo you can run in front of the class.**

Two structural choices worth making deliberately:

1. **One project covering both subjects, or two?** One fused project is better: it halves the work, and it gives you the strongest possible opening line ("this is the same pipeline seen from the graphics side and the architecture side"). All six ideas below are designed to be *fused*. If your department insists on two separate submissions, note the split point given for each idea.
2. **Which EL format?** Pick this before you pick the idea, because it changes how hard the work must be:
   - **Competitive Study Paper** — easiest to make rigorous in one semester. You compare N implementations of one thing and explain *why* the numbers differ. Low risk, still high marks. → Ideas **2, 4, 6**.
   - **Research Paper** — highest ceiling, needs a genuine delta and a baseline you beat or model. → Ideas **1, 3, 5**.
   - **End-semester Research Work** — essentially "Research Paper" with less polish expected on related-work.

---

## 1. Syllabus map — what the project must visibly touch

This is the checklist your examiner will mentally run through. Use it to *claim coverage explicitly* on a slide; don't make them hunt for it.

### CGVR (CS373IA)

| Unit | Content | Cheap way to hit it convincingly |
|---|---|---|
| I | OpenGL API, graphics pipeline as state machine, primitives & attributes, RGB/indexed colour, display lists; VR: three I's, five classic components | Build at least one renderer in raw OpenGL; show the state-machine and pipeline stages with a diagram *of your own code* |
| II | Input devices, logical devices, measure/trigger, input modes, event-driven input, menus; VR trackers/navigation/gesture, sound + haptics | Interactive demo with event callbacks; if VR, use real tracker pose data |
| III | Line + midpoint-circle algorithms, scan-line polygon fill, boundary/flood fill, viewing pipeline, window→viewport, Cohen–Sutherland, Liang–Barsky, Sutherland–Hodgman | Implement them yourself (not `glLine`), then parallelise — this is where PAGP meets CGVR |
| IV | 2D/3D transforms, homogeneous coords, composite transforms; 3D viewing, aspect ratio, viewports, 3D clipping, projection classification; visible-surface detection: back-face, z-buffer, scan-line, depth-sort, **BSP**, area subdivision, **octree** | Contrast two visible-surface strategies empirically (z-buffer vs depth-sort is the sharpest) |
| V | Modelling: object shape/appearance, kinematics (homogeneous matrices, position, invariants, hierarchies), physical modelling (collision detection, surface deformation, **force computation, force smoothing, haptic texturing**), behaviour modelling | Any physics/collision/haptic-force pipeline covers this unit well; haptics can be *simulated* (see §2.3) |

### PAGP (CS372IA)

| Unit | Content | Cheap way to hit it convincingly |
|---|---|---|
| I | Computer design fundamentals, dependability, measuring/reporting/summarising performance, **quantitative principles** (Amdahl, speedup, energy) | Any real benchmark methodology section; explicitly use Amdahl + roofline |
| II | Symmetric shared-memory multiprocessors, SMP performance, distributed shared memory + directory coherence, **basics of synchronisation**, memory-consistency models | Show an atomics/barrier cost measurement, or a core-scaling curve |
| III | Vector architecture, **SIMD ISA extensions**, GPUs, loop-level parallelism; CUDA model (threads/blocks/grids, SMs, warps, compilation), **memory hierarchy**: local/registers, shared, constant, texture/surface | The heart of every idea here. For the memory hierarchy, deliberately place one array in shared, one in constant, one in texture and measure |
| IV | Parallel algorithm design: preliminaries, **decomposition**, task/interaction characteristics, **mapping/load balancing**, containing interaction overhead; **MPI**: building blocks, topologies, overlapping comm with compute, collectives, groups/communicators | One MPI stage (even 4 ranks on one machine) + a decomposition/load-balance discussion |
| V | **OpenACC**: syntax, compute constructs, data environment, loop-level parallelism, kernels vs parallel loops, three levels of parallelism, compiling; applied GPU programming via **PyTorch, TensorFlow, Python Numba** | One port in OpenACC or Numba + one PyTorch/JAX/NumPy vectorised version |

**Minimum-defence combo:** if a project hits CGVR III + IV + V and PAGP I + III + IV + V, you can defend it in either viva. Every idea below does at least that.

---

## 2. The six ideas

Ranked below by "likely marks per unit of pain", not by ambition. All ship in one semester by a 2–4 person team.

---

### 2.1 Idea A — **RasterBench**: every CGVR raster algorithm, three ways

> *Implement each classic raster primitive from CGVR Unit III — Bresenham/DDA lines, midpoint circle, scan-line polygon fill, boundary & flood fill, Cohen–Sutherland, Liang–Barsky, Sutherland–Hodgman — in scalar C++, in SIMD (Google Highway), and in CUDA. Then build a measured cost model of which ones are actually worth a GPU.*

**Why this is the safest high-scoring pick.** Every single line of the project maps to a named syllabus topic in *both* subjects. There is nothing to invent, so nothing can go wrong — but the *finding* is genuinely non-obvious, which is what makes it a paper rather than homework.

**EL format fit:** Competitive Study Paper (primary) — or Research Paper if you push the cost model further than the measurements.

**Syllabus hits**

| | |
|---|---|
| CGVR | **III** (all of it — you implement the textbook algorithms literally), IV (clipping → 3D clipping, projections; z-buffer for the fill path), I (OpenGL pipeline as the "hardware baseline" you compare against) |
| PAGP | **III** (SIMD ISA extensions, GPU arch, warps, memory hierarchy), **I** (Amdahl, speedup, roofline — the whole spine of the paper), **IV** (decomposition + load balancing: parallel line clipping is a *perfect* irregular-workload case study), **V** (a Numba version of one algorithm, API-cheap), II (atomics for flood fill's work-queue) |

**Building blocks** (all verified live)

| Repo | ★ | What you take from it | Why it's a building block and not a shortcut |
|---|---|---|---|
| [`google/highway`](https://github.com/google/highway) | 5,985 | `hwy/highway.h`, `hwy/ops/*` — runtime-dispatch SIMD with one source for SSE4/AVX2/AVX-512/NEON | Intel/Google's production SIMD layer. You get portable SIMD without writing four codepaths; the paper's axis becomes "SIMD width", not "CPU vendor" |
| [`google/skia`](https://github.com/google/skia) | 11,036 | `src/core/SkRasterPipeline*` and `src/opts/SkOpts_*` — a real, SIMD-optimised 2D raster pipeline | Your "industry baseline" to beat/compare. Cite it in related work; borrow its structure for your stage-based design |
| [`ssloy/tinyrenderer`](https://github.com/ssloy/tinyrenderer) | 24,518 | `TinyRenderer/` (`our_gl.cpp`, `geometry.cpp`, `tgaimage.cpp`) — line, triangle, and z-buffer software rendering | Your scalar C++ baseline + image output plumbing so you can diff against a reference picture |
| [`NVIDIA/cuda-samples`](https://github.com/NVIDIA/cuda-samples) | 9,768 | `Samples/0_Introduction/*` for kernel scaffolding; performance samples for timing harness | Removes the "how do I write and time a kernel" overhead; you spend your time on the algorithms |
| [`numba/numba`](https://github.com/numba/numba) | 11,215 | `@cuda.jit` + `@vectorize` for the Python/Numba port | Directly satisfies PAGP Unit V "applied GPU programming via Python Numba" |
| [`cupy/cupy`](https://github.com/cupy/cupy) | 12,409 | NumPy-compatible GPU arrays for the "no CUDA code at all" data point | Gives the paper its fourth rung: scalar → SIMD → CUDA → CuPy-lazy |

**Your delta (what's actually yours)**

1. A **unified harness**: same scene, same resolution, same output images, four implementations, one CSV of timings. Nobody has published that for the textbook algorithm set.
2. A **break-even model**: for each primitive, the input size at which GPU beats SIMD beats scalar — expressed as a formula, then validated. This is the paper's headline result.
3. The **irregularity finding**: flood fill and boundary fill are data-dependent and diverge inside a warp; scan-line fill is embarrassingly parallel over scanlines. You'll show that "GPU is faster" is false for half the primitive set at typical sizes.

**Experiment plan**

- Sweep: image 256²→4096², line length 1→10⁴ px, polygon vertex count 3→10⁴, fill region fill-ratio 5%→95%.
- Metrics: throughput (lines/s, px/s), GB/s vs roofline, speedup vs scalar, warp-divergence proxy (`ncu` `smsp__thread_inst_executed_per_inst_executed`), kernel launch overhead share, % of peak.
- Baselines: scalar C++ (`-O2`), scalar C++ + Highway, CUDA, OpenGL hardware raster (as the "we can never win" reference line).
- Tooling: **Nsight Compute** for the GPU side, `perf`/`VTune` (or just `clock_gettime` + repeated trials) for CPU. State your statistical method — ≥30 reps, report median + IQR, not the best run. Examiners love this.

**Demo:** a side-by-side live viewer — same line/polygon drawn by all three backends, with a live timer overlay and a slider for size. One keystroke to swap backend. Visible, undeniable, takes 2 minutes to build on top of the harness.

**Feasibility:** Difficulty ●●○○○ · ~8–10 weeks · any CUDA GPU or Colab/Kaggle T4 · no VR hardware needed.
**Biggest risk:** the paper becomes a benchmark dump. **Mitigation:** force yourself to write the *model* (break-even formula) in week 6 and then design experiments to test it — that reframes everything as hypothesis-driven.

**Paper framing**
- *Title:* "Raster Primitives Revisited: Where GPU Offload Actually Pays Off for Classical 2D Graphics Algorithms"
- *Contributions:* (1) an open four-backend implementation of the CGVR Unit III algorithm set; (2) a validated break-even model for GPU offload as a function of workload irregularity; (3) a quantified account of SIMD-width vs thread-parallelism returns for raster workloads.
- *Position against:* Skia's SkRasterPipeline design notes; the classic "SIMD vs GPU for 2D" performance literature; roofline literature (Williams et al., CACM 2009).

---

### 2.2 Idea B — **SplatLab**: a from-scratch CUDA Gaussian-splatting rasterizer with an OpenGL baseline

> *Implement the forward pass of 3D Gaussian Splatting in raw CUDA — tile binning, per-tile depth sorting, alpha compositing in shared memory — and dissect where the frame time goes, comparing against an OpenGL hardware-raster baseline and a CPU reference.*

**Why this is the highest-ceiling pick.** It is the single hottest topic in real-time graphics right now, it is *exactly* a graphics-pipeline problem and *exactly* a GPU-memory-hierarchy problem, and the "where does the time go" question is genuinely open and publishable-adjacent. It also demos beautifully.

**EL format fit:** Research Paper.

**Syllabus hits**

| | |
|---|---|
| CGVR | **I** (you build the OpenGL baseline: pipeline, state machine, attributes, RGB), **III** (software rasterisation path, scan-conversion of the splat footprint), **IV** (3D transforms + projection of 3D covariances; visible-surface detection — splatting uses **depth-sort + alpha blending**, the textbook alternative to **z-buffer**, which is a dream contrast for Unit IV), **V** (object visual appearance, viewing the 3D world; stereo/VR viewer) |
| PAGP | **III** (the whole point: warps, `__shfl_*`, shared-memory tiling, bank conflicts, constant/texture memory), **IV** (decomposition into tiles, load balancing when splats overlap tile boundaries), **II** (atomics for tile counters, memory consistency), **I** (Amdahl: what fraction of frame time is sortable/parallelisable), **V** (train with PyTorch — gsplat/PyTorch is explicitly Unit V's "applied GPU programming") |

**Building blocks** (all verified live)

| Repo | ★ | What you take from it | Note |
|---|---|---|---|
| [`graphdeco-inria/gaussian-splatting`](https://github.com/graphdeco-inria/gaussian-splatting) | 24,492 | `submodules/diff-gaussian-rasterization/cuda_rasterizer/{forward.cu,rasterizer_impl.cu,auxiliary.h}` — the canonical forward rasterizer | **Licence is INRIA's own, non-commercial (SPDX "NOASSERTION").** Read it as a specification; write your own kernels. Do not ship their code. |
| [`nerfstudio-project/gsplat`](https://github.com/nerfstudio-project/gsplat) | 5,907 | `gsplat/cuda/` kernels — production tuning, Apache-2.0 | **Use this one if you want permissive code.** It's the cleaner starting point and has a friendly API. Prime "prior art" to diff against. |
| [`mrdoob/three.js`](https://github.com/mrdoob/three.js) | 118,750 | `examples/jsm/webxr/*`, `src/renderers/WebGLRenderer.js` | Gets you a stereo VR viewer for free — and the "reduce to practice in VR" slide that CGVR Unit V wants |
| [`ssloy/tinyrenderer`](https://github.com/ssloy/tinyrenderer) | 24,518 | CPU reference rasteriser scaffolding | Your correctness oracle: same scene, CPU vs GPU, diff the images |
| [`NVIDIA/cuda-samples`](https://github.com/NVIDIA/cuda-samples) | 9,768 | Radix sort, scan, warp intrinsics patterns | The tile-sort step is a small radix sort over i64 keys — this is the reference |
| [`NVlabs/instant-ngp`](https://github.com/NVlabs/instant-ngp) | 17,606 | Comparison point: hash-grid NeRF + CUDA | Use only as the "the alternative approach" baseline in related work — don't build on it |

**Your delta**

Splatting is crowded, so the delta must be *analytical*, not "a faster renderer". Three defensible options — pick one:

- **(B1) Component cost model.** Break the frame into project → cull → duplicate-across-tiles → sort → composite, measure each independently, and produce a model predicting frame time from (splat count, screen coverage, tile size). Existing papers report end-to-end FPS; nobody publishes the decomposition for *your* hardware.
- **(B2) Tile-size study.** Tile size trades binning cost against sort cost against shared-memory pressure and bank conflicts. Sweep it and find the optimum as a function of resolution and splat density. Very defensible and cheap to run.
- **(B3) Sorting alternatives.** Depth-sort per tile is the bottleneck and the literature already has partially-sorted / approximate variants. Implement two and quantify the visual-error vs speed trade — with a real metric (PSNR/SSIM vs the exact-sort reference).

**Experiment plan**

- Scenes: 2–3 public scenes (e.g. Mip-NeRF 360 / Tanks & Temples captures), plus a synthetic density sweep so you control splat count.
- Sweeps: splats 10⁴→10⁶, resolution 720p→4K, tile size 8/16/32/64, block size 64/128/256/512.
- Metrics: ms/frame and its component breakdown; splats/s; achieved occupancy; registers/thread (`nvcc --ptxas-options=-v`); shared-memory bank conflicts and `L1/TEX` hit rate (`ncu`); image quality vs CPU reference; VR-relevant frame budget (11.1 ms for 90 Hz stereo).
- Baseline: your own naive CUDA version (one thread per splat, global-memory blending) → this shows the *architectural* win, and is far more honest than comparing to gsplat.

**Demo:** live viewer, stereo, with an on-screen split: your CUDA raster on the left, OpenGL reference on the right, frame-time histogram underneath. Turning tile size with a key while the histogram moves is a 30-second knockout demo.

**Feasibility:** Difficulty ●●●●○ · ~10–12 weeks · any CUDA GPU ≥6 GB (run at 720p on a 4 GB card) · no headset needed (side-by-side stereo on a monitor is a valid VR demo; WebXR-on-phone is the bonus).
**Biggest risks:** (a) the EWA covariance-projection maths — *mitigate by starting with spherical 2D splats, add 3D covariance in week 4*; (b) scope creep into training — *mitigate by freezing the model: use gsplat's trained output, you only write the forward pass*; (c) licence contamination from the INRIA repo — *mitigate by reading, never copying, and by having gsplat as the permissive reference*.

**Paper framing**
- *Title:* "A Component-Level Cost Model for Tile-Based Gaussian Splatting"
- *Contributions:* (1) an instrumented open rasterizer with per-stage timing; (2) a parameterised model of frame time in splat count, coverage, and tile geometry; (3) an empirical characterisation of the tile-size optimum and its sensitivity to bank conflicts.
- *Position against:* Kerbl et al., SIGGRAPH 2023 (3DGS); gsplat (Ye et al.); StopThePop / hierarchical-sort variants (2024); EWA splatting (Zwicker et al. 2001) — cite the ancestor for the covariance maths.

---

### 2.3 Idea C — **VRPhys**: GPU collision + kinematics inside an 11.1 ms stereo frame

> *Build a small stereo OpenGL scene, put broad-phase (uniform grid) + narrow-phase (sphere/capsule/convex GJK) collision and rigid-body integration on the GPU, and hit a hard 90 Hz frame budget. Then model exactly where you run out of budget.*

**Why:** CGVR Unit V is *literally* "kinematics modelling (homogeneous matrices, invariants, hierarchies) + physical modelling (collision detection, surface deformation, force computation, force smoothing, haptic texturing) + behaviour modelling". This idea is a direct transcription of that unit into code. Nothing else here covers Unit V as completely.

**EL format fit:** Research Paper (or End-semester Research Work).

**Syllabus hits**

| | |
|---|---|
| CGVR | **V** (all of it — this is the unit), **I** (five classic VR system components; the three I's — build your latency argument on "immersion"), **IV** (stereo: projections, aspect ratio, viewports, 3D clipping), **II** (tracker input, event-driven input, haptic output device model) |
| PAGP | **III** (CUDA kernels for broad/narrow phase), **II** (synchronisation + memory consistency, and the *coherence dilemma*: physics must be sequential-ish, rendering parallel), **IV** (decomposition — spatial decomposition of contact pairs; **overlapping communication with computation** maps 1:1 onto CPU↔GPU async copies), **V** (OpenACC port of the integrator), **I** (the frame budget *is* a quantitative-design problem) |

**Building blocks** (all verified live)

| Repo | ★ | What you take from it | Note |
|---|---|---|---|
| [`bulletphysics/bullet3`](https://github.com/bulletphysics/bullet3) | 14,868 | `src/Bullet3OpenCL` (GPU broadphase: `btGpu3DGridBroadphase`, `btGpuNarrowphase`), `examples/OpenCL`, `examples/MultiThreadedDemo`, `pybullet` | zlib licence, VR-focused by design. **Its GPU path is OpenCL, not CUDA — porting the broadphase to CUDA is a clean, honest contribution.** |
| [`NVIDIA-Omniverse/PhysX`](https://github.com/NVIDIA-Omniverse/PhysX) | 4,844 | `physx/` (GPU rigid bodies), `physx/snippets/` for runnable harnesses | BSD-3. Your strong industrial baseline: "can a student kernel beat PhysX on this workload?" — often yes, for narrow workloads. |
| [`jrouwe/JoltPhysics`](https://github.com/jrouwe/JoltPhysics) | 12,325 | MIT, multithreaded CPU rigid bodies; used in shipped AAA titles | The *right* CPU baseline: it's what a real game uses, so beating it means something |
| [`google-deepmind/mujoco`](https://github.com/google-deepmind/mujoco) | 18,237 | Apache-2.0; `MJX`/GPU path | Ground-truth contact correctness reference — you need one, or "my physics is wrong but fast" is unanswerable |
| [`godotengine/godot`](https://github.com/godotengine/godot) | 120,285 | OpenXR is built into `modules/openxr` on Godot 4.x | ⚠️ **Do not use `GodotVR/godot_openxr`** — it's the Godot **3.x** plugin, verified last pushed Dec 2022, explicitly "maintenance mode". On Godot 4 use the built-in path. |
| [`KhronosGroup/OpenXR-SDK`](https://github.com/KhronosGroup/OpenXR-SDK) | 1,168 | `src/loader/` — the loader, if you want native XR without an engine | Apache-2.0. Only needed for the native path. |
| [`immersive-web/webxr-samples`](https://github.com/immersive-web/webxr-samples) | 1,167 | Reference WebXR pages: session setup, reference spaces, hand/controller input | Your **no-headset escape hatch** |

**Your delta:** a **latency budget analysis**. Break the 11.1 ms into sim / CPU→GPU sync / render / present, measure each, and show which one you actually fail on. Then show a GPU broadphase that wins for one workload class (dense pile) and loses for another (sparse, fast-moving) — a *conditional* result is more credible than a uniform win.

**Speaking of hardware — the honesty slide.** You probably don't have a headset. That is fine, if you say so and measure something real:
- **Tier 1 (no hardware):** Godot 4's XR simulator, or render side-by-side stereo to a monitor. Measure *frame time* and *sim latency*, not motion-to-photon. Say "we measure the compositor-independent budget", precisely.
- **Tier 2 (phone + Cardboard):** WebXR on an Android phone in a ₹200 cardboard viewer. Real stereo, real head tracking, real 60–72 Hz vsync constraint. This is the best effort/reward ratio in the entire document.
- **Tier 3 (borrowed Quest):** full motion-to-photon via `XR_frame_timing`-style timestamps. Mention it, don't bank on it.

**Haptics without hardware:** implement the *software half* of Unit V's haptic pipeline — compute penetration depth + contact normal from your collision pass, run a **proxy/god-object** force model, then apply **force smoothing** (a first-order filter to kill the force discontinuity that causes device chatter) and a **haptic texture** (a spatial force-modulation function sampled by contact position). Drive it into a graph and, optionally, a gamepad rumble motor or a phone vibration API. That covers "Force Computation, Force Smoothing and Mapping, Haptic Texturing" with zero hardware, and *measuring the smoothing filter's stability* is a genuinely nice little experiment.

**Feasibility:** Difficulty ●●●●○ (maths and correctness risk, not setup risk) · ~10–12 weeks · any CUDA GPU · optionally a phone.
**Scope discipline is the make-or-break.** Restrict shapes to **spheres and capsules** in week 1 and refuse convex meshes unless you're ahead of schedule. Contact *correctness* is where projects die.

**Paper framing**
- *Title:* "Where the Frame Budget Goes: GPU Broad-Phase Collision for 90 Hz Stereo VR"
- *Contributions:* (1) a stage-wise latency decomposition for a VR physics+render loop; (2) a CUDA broad-phase with measured crossover behaviour vs PhysX and Jolt; (3) a hardware-free haptics pipeline demonstrating force smoothing's effect on contact stability.

---

### 2.4 Idea D — **Portability Tax**: one kernel, five programming models

> *Write the same simulation five ways — CUDA C, OpenACC, MPI, Numba, and Taichi (or CuPy/PyTorch) — and quantify the performance you lose per unit of programmer effort. That's the "portability tax".*

**Why this is the best fit if the EL must be PAGP-centric.** It covers **all five PAGP units** with almost no waste, it is a *literal* "Competitive Study Paper" (one of your four allowed formats), and the "effort" axis is what makes it a paper instead of a spreadsheet of FPS numbers.

**EL format fit:** Competitive Study Paper. Textbook fit.

**Syllabus hits**

| | |
|---|---|
| PAGP | **V** (OpenACC syntax, compute constructs, data environment, loop-level parallelism, kernels vs parallel loops, three levels of parallelism, compiling; *plus* applied GPU via PyTorch/Numba — this unit is the core), **IV** (MPI: building blocks, topologies, overlapping comm with compute, collectives, groups/communicators — decompose a grid across ranks), **III** (CUDA model + memory hierarchy, incl. texture memory for the pressure solve), **II** (SMP performance, synchronisation, memory consistency), **I** (performance measurement, Amdahl, speedup definitions, energy) |
| CGVR | **I** (real-time OpenGL rendering of the simulation — required to make it a *graphics* project too), **V** (surface deformation / force computation if you pick a deformable medium), **III** (the render path) |

**Building blocks** (all verified live)

| Repo | ★ | What you take from it | Note |
|---|---|---|---|
| [`taichi-dev/taichi`](https://github.com/taichi-dev/taichi) | 28,458 | The `mpm88` MLS-MPM example — ~90 lines that run on GPU, the canonical demo of the whole approach | Apache-2.0. Your "highest productivity" rung. Also: its AOT/SNode system is a great Discussion section |
| [`NVIDIA/warp`](https://github.com/NVIDIA/warp) | 7,322 | GPU simulation kernels in Python, Apache-2.0, actively pushed daily | The *second* high-productivity rung, and a fairer comparison to Taichi than Numba |
| [`NVIDIA/cuda-samples`](https://github.com/NVIDIA/cuda-samples) | 9,768 | Baseline kernels + timing harness | Your "maximum effort, maximum control" rung |
| [`muellermichel/Hybrid-Fortran`](https://github.com/muellermichel/Hybrid-Fortran) | 141 | **"Accelerate with CUDA, OpenACC and OpenMP — Unified and Performance Portable"** (LGPL-3.0) | The single best-matched scaffold in this whole document for a CUDA-vs-OpenACC study. It exists *to* be this comparison. Low stars, old (last push 2023) — but as a *structure* to imitate, ideal. LGPL: link, don't paste. |
| [`numba/numba`](https://github.com/numba/numba) | 11,215 | `@cuda.jit`, `@njit(parallel=True)` | Mandated by Unit V anyway |
| [`cupy/cupy`](https://github.com/cupy/cupy) | 12,409 | Drop-in NumPy → GPU | The zero-effort rung; useful as the *floor* of the effort axis |
| [`mpi4py/mpi4py`](https://github.com/mpi4py/mpi4py) | 934 | Collectives, communicators, `Isend`/`Irecv` for overlap | Unit IV's MPI is otherwise hard to demo well; this makes it a Friday afternoon |
| [`google/highway`](https://github.com/google/highway) | 5,985 | SIMD CPU rung | Adds the "how far can you get without a GPU at all?" comparison every examiner asks about |

**Your delta:** the **effort axis**. Nobody benchmarks *effort*, because it's subjective — so make it objective and reproducible:
- Lines of code (non-comment, non-blank, measured with a tool — `cloc`/`tokei`, not by hand).
- Distinct concepts a programmer must learn (count them against a fixed list you publish in the paper).
- Wall-clock developer hours per implementation (self-reported, timestamped via git commits — commit granularity is your evidence, and it's honest).
- **Then** plot performance vs effort and compute a "tax" (e.g. % of CUDA performance retained per order-of-magnitude reduction in LOC).

**Experiment plan**

- Kernel: pick **2D stable fluids** (Semi-Lagrangian advection + Jacobi pressure solve) or **MLS-MPM**. Fluids are better for a competitive study: the Jacobi solve is bandwidth-bound (crisp roofline story), the advection is memory-latency-bound (crisp divergence story).
- Grid 256²→4096², 100 steps, discard first 10.
- Metrics: MLUPS, % of peak bandwidth, J/step via `nvidia-smi` power sampling, and the effort metrics above.
- MPI runs: single node, 1/2/4/8 ranks — legitimate, and you should say clearly that you measured a single node with N ranks (don't imply a cluster).
- Sanity: all five implementations must produce the same field to within FP tolerance. Publish the divergence check — it's the credibility slide.

**Feasibility:** Difficulty ●●●○○ · ~10 weeks · any CUDA GPU; OpenACC needs the **NVIDIA HPC SDK** — free, but effectively **Linux or WSL2**, so budget a day for WSL2 + `nvc`.
**Biggest risk:** five implementations is five× the bugs. **Mitigation:** make the Python reference the *specification*, and diff every port against it after every kernel. Write the diff harness in week 1, not week 8.

**Paper framing**
- *Title:* "The Portability Tax: Quantifying Performance Lost per Unit of Programmer Effort Across Five Parallel Programming Models"
- *Contributions:* (1) a like-for-like five-model implementation of one non-trivial kernel with bit-level cross-validation; (2) an objective, tool-measured effort metric and the resulting effort-vs-performance curve; (3) a per-model diagnosis of *which* architectural feature you gave up (and cost you the most).

---

### 2.5 Idea E — **OctreeVR**: visible-surface acceleration for volumetric VR

> *A GPU volume ray-caster with octree/BSP space-skipping — the acceleration structures CGVR Unit IV names explicitly — with a transfer-function editor, in stereo, and a measured study of level-vs-speedup-vs-quality.*

**Why:** CGVR Unit IV lists **octree** and **BSP-tree** among the visible-surface-detection methods, and PAGP Unit III lists **texture memory**. Volumetric ray casting hits both at once: the volume is a 3D texture, and the octree is the visibility acceleration structure. It's the most direct "two syllabi, one mechanism" pairing in the document, and it's beautiful on screen.

**EL format fit:** Research Paper (lighter delta needed — a careful characterisation is enough).

**Syllabus hits**

| | |
|---|---|
| CGVR | **IV** (visible-surface detection: classification, back-face, z-buffer, scan-line, depth-sort, **BSP**, area subdivision, **octree** — you implement the two exotic ones), **I** (pipeline, state machine, display lists), **V** (object appearance via transfer functions, collision with the volume, viewing the 3D world), **III** (raster path for the 2D slice views) |
| PAGP | **III** (texture memory — literally the 3D texture; plus constant memory for the octree), **IV** (decomposition of the octree across streams/ranks; load balancing — empty space makes this *irregular*, which is Unit IV's whole point), **II** (atomics for the octree build), **I** (roofline — ray casting is bandwidth-bound and the roofline explains everything), **V** (Numba or PyTorch for the octree build / a learned transfer function) |

**Building blocks** (all verified live)

| Repo | ★ | What you take from it | Note |
|---|---|---|---|
| [`NVIDIA/cuda-samples`](https://github.com/NVIDIA/cuda-samples) | 9,768 | `Samples/5_Domain_Specific/volumeRender` — the classic CUDA volume ray-caster with a transfer function | Your starting point and reference. Then add the octree: measurable, bounded, and clearly yours. |
| [`Kitware/VTK`](https://github.com/Kitware/VTK) | 3,235 | `Rendering/Volume/`, `Rendering/OpenGL2/` — production GPU volume rendering, plus real medical I/O | BSD-3. Also solves your **data problem**: DICOM/NIfTI readers |
| [`inviwo/inviwo`](https://github.com/inviwo/inviwo) | 531 | Visualization workshop: transfer-function editors, volume processors (verified BSD-3-Clause) | Best place to steal UX ideas for the TF editor; lower activity than VTK, still pushed daily |
| [`mrdoob/three.js`](https://github.com/mrdoob/three.js) | 118,750 | `examples/jsm/webxr/`, volume rendering example | Stereo VR viewer, no engine needed |
| [`webgpu/webgpu-samples`](https://github.com/webgpu/webgpu-samples) | 2,194 | Modern graphics API path, **BSD-3-Clause verified** | Good "we also implemented it in the modern API" comparison |
| [`google/filament`](https://github.com/google/filament) | 20,756 | Apache-2.0, mobile-first real-time renderer | Only if you go the "VR viewer in a real engine" route |

**Your delta:** the octree *is* the contribution, if you characterise it properly — build it on GPU (parallel reduction over 8³ bricks, then a bottom-up merge), and measure: octree level × speedup × image error against the dense path. Add the honest negative result if low levels hurt (they do, for dense volumes) and explain it with the roofline.

**Feasibility:** Difficulty ●●●○○ · ~10 weeks · any CUDA GPU with ≥4 GB (volumes are small) · no VR hardware needed.
**Data you can use without buying anything:** public CT/MRI sets (DICOM samples, NIfTI test data), or procedurally generate a volume — a signed-distance field of any mesh gives you a perfect, free, controllable test volume with known empty space. **Procedural is the smarter choice for the paper** because you control the fill ratio, which is your independent variable.

---

### 2.6 Idea F — **Tracing Shootout**: Embree (SIMD + threads) vs CUDA vs WebGPU

> *One scene, one BSDF, three backends. Dissect BVH build vs traversal, measure SIMD-width ROI on the CPU and thread-scaling against memory bandwidth, and compare to the "just use the GPU" assumption.*

**Why:** it is the sharpest possible demonstration of PAGP Units I–III (quantitative principles, TLP, SIMD ISA extensions) *and* CGVR Unit IV (visible-surface detection, projections, 3D clipping) at the same time. Embree is Intel's production ray-tracing kernel library — arguably the most sophisticated piece of SIMD code in public hands, which makes it a phenomenal building block *and* a phenomenal baseline.

**EL format fit:** Competitive Study Paper.

**Syllabus hits**

| | |
|---|---|
| CGVR | **IV** (visible surface detection: BSP/octree → BVH is the modern descendant; projections; 3D clipping), **III** (rasterisation vs ray casting — the classic "both paths" comparison), **I** (pipeline) |
| PAGP | **I** (Amdahl, speedup, strong vs weak scaling — this is the paper's spine), **II** (SMP performance, shared-memory scaling, NUMA effects, memory consistency in a task scheduler), **III** (SIMD ISA extensions — Embree's packet/stream modes *are* the topic), **IV** (decomposition into tasks, load balancing via work-stealing, containing interaction overhead), **V** (a PyTorch/ONNX denoiser as the "learned post-process" rung) |

**Building blocks** (all verified live)

| Repo | ★ | What you take from it | Note |
|---|---|---|---|
| [`RenderKit/embree`](https://github.com/RenderKit/embree) | 2,776 | `kernels/` — BVH builders (`bvh_builder.cpp`), traversal, `rtcore` API | Apache-2.0. Huge, well-engineered, actively pushed. Use its API as your CPU backend |
| [`madmann91/bvh`](https://github.com/madmann91/bvh) | 1,179 | `src/bvh/v2/*` — header-only parallel BVH build (sweep SAH, top-down builder) | MIT, and *much* easier to instrument than Embree. **This is the one to hack on**; use Embree as the closed-box industrial baseline |
| [`webgpu/webgpu-samples`](https://github.com/webgpu/webgpu-samples) | 2,194 | Compute-shader ray tracing reference (BSD-3 verified) | Your third backend without a second toolchain |
| [`NVIDIA/cuda-samples`](https://github.com/NVIDIA/cuda-samples) | 9,768 | CUDA ray-tracing / BVH samples | CUDA backend scaffolding |
| [`mitsuba-renderer/mitsuba3`](https://github.com/mitsuba-renderer/mitsuba3) | 2,984 | Retargetable renderer with CUDA/OptiX and scalar backends | The perfect **"when does hardware RT actually pay"** reference point — it's literally designed to compare backends |
| [`google/highway`](https://github.com/google/highway) | 5,985 | SIMD primitives for your own narrow-phase | Needed if you write your own packet traversal |

**Your delta:** strong-vs-weak scaling curves and the **SIMD-width ROI** curve. Concretely: fix the scene, sweep core count 1→N and SIMD width (SSE4 / AVX2 / AVX-512 via Embree build flags), and show where each stops paying. The interesting, quotable result is usually "beyond AVX2 the traversal is memory-bound, so wider SIMD buys ~nothing on this scene" — a concrete counterexample to the naive intuition, straight out of PAGP Unit I.

**Feasibility:** Difficulty ●●●○○ · ~8–10 weeks · a multicore CPU + any GPU · Embree builds cleanly with CMake on Windows.
**Biggest risk:** three GPU/CPU toolchains. **Mitigation:** drop WebGPU if you're behind — CPU vs CUDA is a complete paper.

---

## 3. Pick one

Scores are 1–5, higher is better except Effort and Risk (higher = worse).

| # | Idea | Format | Effort | Risk | Demo wow | CGVR units | PAGP units | Novelty headroom | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| **A** | **RasterBench** | Competitive study | **2** | **2** | 3 | I, III, IV | I, II, III, IV, V | 3 | **Safest. Best marks per hour.** |
| B | SplatLab | Research | 4 | 4 | **5** | I, III, IV, V | I, II, III, IV, V | **5** | Highest ceiling, real risk |
| C | VRPhys | Research | 4 | 4 | **5** | **all five** | I, II, III, IV, V | 4 | Best Unit V coverage; hardware caveat |
| D | Portability Tax | Competitive study | 3 | 3 | 2 | I, III, V | **all five** | 4 | Best if PAGP-centric |
| E | OctreeVR | Research | 3 | 2 | **4** | I, III, IV, V | I, II, III, IV, V | 3 | Best effort/wow ratio |
| F | Tracing Shootout | Competitive study | 3 | 3 | 4 | I, III, IV | I, II, III, IV, V | 4 | Strong on PAGP theory |

### Recommendation

**Default: Idea A (RasterBench).** If you want one line of reasoning: it is the only idea where *every* deliverable is also a syllabus line, so the viva has no weak flank, and the paper's shape (hypothesis → model → measurement) is the one that survives a one-semester timeline. It is also the only one where you can lose a week and still finish.

**If you have ≥1 strong systems programmer and 12 clear weeks: Idea B (SplatLab).** It is the most presentable result in the set and the most likely to be genuinely impressive to a panel that has seen a hundred "I made a game in Unity" projects. Accept that you may end at 70% scope — that's still a strong project, whereas A at 70% is a weak one.

**If the EL must be PAGP-flavoured: Idea D.** Full syllabus coverage, and the "effort axis" framing is the single most original *idea* here even though each individual piece is routine.

**If you want the best demo per unit of work: Idea E.** Procedural volumes remove the data-acquisition risk that kills graphics projects, and octree-vs-dense is a clean, controlled experiment.

**Do not start Idea C** unless someone on the team has written a collision solver before. Contact accuracy is a tar pit, and 12 weeks is not enough to climb out of it *and* write a paper.

---

## 4. If you pick A — a 14-week plan

| Wk | Deliverable |
|---|---|
| 1 | Repo + build system; scalar C++ versions of all seven algorithms; image diff harness against `tinyrenderer` reference |
| 2 | Highway/SIMD versions; correctness diff clean for every primitive |
| 3 | CUDA versions; same diff clean; timing harness with ≥30 reps, median+IQR |
| 4 | OpenGL baseline for comparison; scene/asset generator (random lines, polygons, fill regions with controlled fill-ratio) |
| 5 | Full experiment matrix, first pass; `ncu` profiling captured |
| 6 | **Write the break-even model** (this is the pivot from homework to paper) |
| 7 | Model validation experiments; refine or falsify the model — *a falsified model is a better paper than a vague one* |
| 8 | Numba + CuPy rungs (PAGP Unit V), load-balancing study for clipping (Unit IV) |
| 9 | Live side-by-side demo app |
| 10 | Paper draft v1, all sections |
| 11 | Buffer / fix the weakest result |
| 12 | Paper v2 + slides |
| 13 | Rehearse twice; tighten to time |
| 14 | Backup video of the demo (never demo live without a recording) |

Squares that must be green before you commit at week 3: *(1)* build works on every teammate's machine, *(2)* scalar baseline is image-identical to the reference, *(3)* you have a GPU or confirmed Colab/Kaggle access.

---

## 5. Verified repo shortlist

All checked against the GitHub API on 18 Nov 2026. Stars are live values; "last push" is the important column — anything older than ~18 months is a maintenance risk for a one-semester project.

| Repo | ★ | Last push | Licence | Use it as |
|---|---|---|---|---|
| [`mrdoob/three.js`](https://github.com/mrdoob/three.js) | 118,750 | 2026-11-17 | MIT | WebGL/WebGPU + WebXR viewer |
| [`godotengine/godot`](https://github.com/godotengine/godot) | 120,285 | 2026-11-16 | MIT | Engine + built-in OpenXR (4.x) |
| [`taichi-dev/taichi`](https://github.com/taichi-dev/taichi) | 28,458 | 2026-10-05 | Apache-2.0 | High-productivity GPU DSL (`mpm88`) |
| [`ssloy/tinyrenderer`](https://github.com/ssloy/tinyrenderer) | 24,518 | 2026-07-29 | *no top-level LICENSE found* | CPU rasteriser reference — **reimplement from the chapters, don't copy files** |
| [`graphdeco-inria/gaussian-splatting`](https://github.com/graphdeco-inria/gaussian-splatting) | 24,492 | 2025-10-17 | **INRIA custom, non-commercial (NOASSERTION)** | Specification only — **do not ship** |
| [`google/filament`](https://github.com/google/filament) | 20,756 | 2026-11-17 | Apache-2.0 | Mobile-first PBR renderer |
| [`google-deepmind/mujoco`](https://github.com/google-deepmind/mujoco) | 18,237 | 2026-11-17 | Apache-2.0 | Contact-correctness ground truth |
| [`NVlabs/instant-ngp`](https://github.com/NVlabs/instant-ngp) | 17,606 | 2026-02-02 | *verify before use* | Related-work baseline only |
| [`bulletphysics/bullet3`](https://github.com/bulletphysics/bullet3) | 14,868 | 2026-10-09 | zlib | VR-focused physics; GPU path is OpenCL |
| [`jrouwe/JoltPhysics`](https://github.com/jrouwe/JoltPhysics) | 12,325 | 2026-11-16 | MIT | Strong CPU physics baseline |
| [`cupy/cupy`](https://github.com/cupy/cupy) | 12,409 | 2026-11-16 | MIT | Zero-effort GPU rung |
| [`numba/numba`](https://github.com/numba/numba) | 11,215 | 2026-11-16 | BSD-2-Clause | PAGP Unit V requirement |
| [`google/skia`](https://github.com/google/skia) | 11,036 | 2026-11-17 | BSD-3-Clause | Industrial 2D SIMD baseline |
| [`NVIDIA/cuda-samples`](https://github.com/NVIDIA/cuda-samples) | 9,768 | 2026-11-04 | NVIDIA BSD-3-style | Kernel scaffolding, `volumeRender` |
| [`NVIDIA/warp`](https://github.com/NVIDIA/warp) | 7,322 | 2026-11-17 | Apache-2.0 | Python GPU simulation |
| [`google/highway`](https://github.com/google/highway) | 5,985 | 2026-11-17 | Apache-2.0 | Portable SIMD with runtime dispatch |
| [`nerfstudio-project/gsplat`](https://github.com/nerfstudio-project/gsplat) | 5,907 | 2026-09-19 | Apache-2.0 | **Permissive** splatting rasteriser |
| [`NVIDIA-Omniverse/PhysX`](https://github.com/NVIDIA-Omniverse/PhysX) | 4,844 | 2026-10-31 | BSD-3-Clause | Industrial GPU rigid bodies |
| [`Kitware/VTK`](https://github.com/Kitware/VTK) | 3,235 | 2026-11-15 | BSD-3-Clause | Volume rendering + DICOM/NIfTI I/O |
| [`mitsuba-renderer/mitsuba3`](https://github.com/mitsuba-renderer/mitsuba3) | 2,984 | 2026-10-30 | BSD-3-Clause | Retargetable renderer (backend comparison) |
| [`RenderKit/embree`](https://github.com/RenderKit/embree) | 2,776 | 2026-11-12 | Apache-2.0 | Ray-tracing kernels (the CPU baseline) |
| [`NVIDIA/cccl`](https://github.com/NVIDIA/cccl) | 2,569 | 2026-11-07 | Apache-2.0 (LLVM exception) | Thrust/CUB/libcudacxx |
| [`webgpu/webgpu-samples`](https://github.com/webgpu/webgpu-samples) | 2,194 | 2026-10-02 | BSD-3-Clause ✔ verified | WebGPU path |
| [`madmann91/bvh`](https://github.com/madmann91/bvh) | 1,179 | 2026-10-16 | MIT | Hackable parallel BVH build |
| [`KhronosGroup/OpenXR-SDK`](https://github.com/KhronosGroup/OpenXR-SDK) | 1,168 | 2026-10-16 | Apache-2.0 | Native XR loader |
| [`immersive-web/webxr-samples`](https://github.com/immersive-web/webxr-samples) | 1,167 | 2026-11-12 | — | WebXR reference (no headset needed) |
| [`mpi4py/mpi4py`](https://github.com/mpi4py/mpi4py) | 934 | 2026-11-17 | BSD-3-Clause | PAGP Unit IV's MPI |
| [`inviwo/inviwo`](https://github.com/inviwo/inviwo) | 531 | 2026-11-17 | BSD-3-Clause ✔ verified | TF-editor UX reference |
| [`GodotVR/godot_openxr_for_godot_3.x`](https://github.com/GodotVR/godot_openxr) | 286 | 2022-12-18 | — | ⚠️ **Godot 3.x only, maintenance mode. Avoid.** |
| [`TEA-Lab/DOGlove`](https://github.com/TEA-Lab/DOGlove) | 147 | 2026-04-18 | MIT ✔ verified | RSS 2025 low-cost open-source haptic force-feedback glove — hardware reference if you ever want real haptics |
| [`muellermichel/Hybrid-Fortran`](https://github.com/muellermichel/Hybrid-Fortran) | 141 | 2023-05-17 | LGPL-3.0 ✔ verified | Structure for a CUDA-vs-OpenACC study |

---

## 6. Licence traps — read before you `git clone`

1. **3D Gaussian Splatting (INRIA)** is *not* open source in the OSI sense. Its licence is research/non-commercial. **Reading the CUDA as a spec is fine; shipping modified copies in a public repo, or in anything you might commercialise, is not.** Use [`gsplat`](https://github.com/nerfstudio-project/gsplat) (Apache-2.0) as your code base instead. This is the single most common mistake students make in this exact area right now.
2. **`tinyrenderer` has no top-level LICENSE file.** Treat it as a course, not a library: reimplement the ideas, don't vendor the files into your submission.
3. **LGPL (`Hybrid-Fortran`)**: fine to study and to link against dynamically from a separate process; do **not** paste its sources into your project.
4. **GPL/AGPL**: avoid entirely for a project you'll publish or demo in a repo. Nothing in the recommended set requires it.
5. Say your licences out loud on your "Implementation" slide. Examiners notice, and it's an easy 30 seconds of credibility.

---

## 7. Environment (Windows, since your workspace is `D:\…`)

| Need | Do this |
|---|---|
| GPU + CUDA | Any compute-capability ≥ 7.0 card. Install the CUDA Toolkit (not just the driver) — you need `nvcc`, `cuda-gdb`, and **Nsight Compute** |
| No local GPU | **Google Colab** (free T4) and **Kaggle** (free T4×2 / P100, ~30 GPU-h/week) are both sufficient for A, B, D, E. You lose interactive demo, so keep one local path for the demo |
| SIMD (Idea A/F) | MSVC ≥ 19.2 + `google/highway` via vcpkg; add `/arch:AVX2`. Highway's runtime dispatch means one build covers SSE4→AVX-512 |
| OpenACC (Idea D) | NVIDIA HPC SDK is free but effectively **Linux/WSL2 only** → budget a day for WSL2 + `nvc`. Test `nvc -acc -Minfo=accel` on "hello world" before committing to Idea D |
| MPI (Idea D) | **MS-MPI** on Windows, or `openmpi` inside WSL2. Running 4 ranks on one machine satisfies Unit IV — just say so honestly |
| OpenGL (all) | GLFW + GLAD (or `glew`); **do not** use deprecated fixed-function calls — CGVR Unit I wants you to understand the modern pipeline, and fixed-function code instantly reads as copied |
| VR without a headset | Godot 4 XR simulator, or WebXR on an Android phone in a cardboard viewer (best effort/reward in this whole doc), or side-by-side stereo on a monitor |
| Volume data (Idea E) | Generate procedurally from an SDF — free, controllable fill ratio, no ethics/DICOM hassle |
| Profiling | `ncu` (Nsight Compute) for kernels: occupancy, bank conflicts, `gld/gst` efficiency, memory throughput vs roofline |
| Reproducibility | Pin versions; commit the exact `nvcc`, driver, and CUDA versions into the README. A reviewer claiming "your numbers don't reproduce" is answerable if you did this |

---

## 8. The presentation itself

Your EL is graded on the *talk*, and a strong project presented badly loses marks. 15–18 minutes:

| # | Slide | Notes |
|---|---|---|
| 1 | Title + team + one-sentence claim | The claim is the paper's thesis, not "we made a project" |
| 2 | The question | Phrase it as a question you didn't know the answer to. This is what makes it feel like research |
| 3 | Why it matters | One real consequence (a frame budget, a device, a cost) |
| 4 | Background — map to syllabus units explicitly | "CGVR Unit III + IV; PAGP Unit I + III + IV." Do not make them infer it |
| 5 | Building blocks | Show the repos you stood on **and what you took from each**. This is your credibility slide and it pre-empts "did you do this or download it?" |
| 6 | Your contribution | Explicitly: repo, then "our delta is X" |
| 7 | Method / architecture | One diagram of *your* code. Not a block diagram of CUDA |
| 8–10 | Results | One figure per slide; axis labels; state n and error bars; **the model-vs-measured plot if you have one** |
| 11 | The surprise | The one result that contradicts intuition. This is the slide people remember |
| 12 | What it means | Interpret, don't just restate numbers |
| 13 | Limits, stated by you | Say what you did not do. Pre-empts the hostile question and earns trust |
| 14 | Live demo or video | 90 seconds, pre-recorded fallback ready |
| 15 | Conclusion + future work | Three bullets, no more |

**Likely questions — have an answer ready:**
- "Is this just a wrapper around `<repo>`?" → your delta slide, plus a commit-count/number-of-lines-you-wrote number.
- "Why didn't you use a profiler / how do you know it's not launch overhead?" → the component breakdown.
- "What's the speedup and against what baseline?" → never quote speedup without the baseline in the same breath.
- "Does this scale?" → your decomposition/scaling curve.
- "Which syllabus topic is this?" → slide 4.

**Do:** rehearse once with a timer, once to a person who doesn't know the project. **Don't:** demo live without a recording; don't show a graph without axis labels; don't say "optimised" without a number.

---

## 9. To narrow this to one recommendation, I need three facts

1. **Which EL format are you required to use?** (Research paper / competitive study / end-sem research work / other) — it decides whether Idea A or Idea B is the right call.
2. **What hardware do you actually have?** Exact GPU model + VRAM, CPU core count, and whether you have a headset or a phone you'd wear in cardboard. No GPU at all is survivable (Colab/Kaggle), but it changes Idea B from "good" to "risky".
3. **How many people, and how strong is the systems/C++ side of the team?** Two people who've written CUDA before and Idea B is excellent. Four people who haven't and Idea C will eat the semester.

Answer those and I'll cut this to one project with a task breakdown, a repo skeleton, and a paper outline.
