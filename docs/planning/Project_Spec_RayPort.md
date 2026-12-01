# Project Spec — **RayPort**: the portability tax of real-time volume rendering

**Team:** Yuva T (1RV23CS301) · Sanvi H S (1RV23CS308) · Yadamreddy Navaneeth (1RV23CS295) — CSE, RV College of Engineering, Bengaluru
**Hardware:** RTX 3070 Ti Laptop (8 GB VRAM) · 32 GB RAM · **Meta Quest 3**
**Goal:** a manuscript submittable to a Q1 journal within the semester
**Literature survey (20 verified papers + Q1 audit checklist):** [Literature_Survey_RayPort.md](Literature_Survey_RayPort.md)
**Working scaffold, built and tested on the 3070 Ti:** [rayport/README.md](rayport/README.md)
**Supersedes:** the "Idea B / SplatVR" direction — see §1, it is not viable any more.

---

## 1. The novelty check — why we are NOT doing VR Gaussian splatting

You asked for "whatever makes it look better for Q1". The intuitive answer for your hardware combo (Quest 3 + 3070 Ti + CUDA + OpenGL) is *stereo 3D Gaussian Splatting in VR with foveation*. I checked arXiv before committing you to it. **That niche is full, and occupied by the people who invented the method.**

| Paper | arXiv | Venue | What it already did |
|---|---|---|---|
| **VRSplat** — *Fast and Robust Gaussian Splatting for VR* | 2505.10144 | I3D'25 (PACMCGIT) | Foveated rasteriser for VR in a single GPU launch, 72+ FPS, controlled user study (n=25). **Co-author: Bernhard Kerbl** — the first author of 3DGS itself. |
| **A3FR** — *Agile 3DGS with Incremental Gaze-Tracked Foveated Rendering in VR* | 2507.04147 | ACM ICS'25 | Gaze-tracked foveated 3DGS, parallelised tracking, up to 2× latency reduction |
| **VR-Splatting** — *Foveated Radiance Field Rendering* | 2410.17932 | ACM (2024/25) | Hybrid peripheral-GS + foveal neural points, user study |
| **PowerGS** — *Display-Rendering Power Co-Optimization for Neural Rendering in XR* | 2509.21702 | SIGGRAPH Asia'25 | Joint render+display power minimisation for 3DGS in XR, includes foveation |
| **EyeNavGS** | 2506.02380 | ACM MM'25 | 6-DoF head+gaze navigation dataset, 46 participants, 12 3DGS scenes, **Quest Pro**, open SIBR viewer fork |
| **Beyond Monoscopic Viewing** | 2609.38525 | 2026 | Shows PSNR/SSIM/LPIPS **fail** to predict stereo 3DGS quality in an HMD |
| **DomeGS** | 2610.37172 | 2026 | Background completion for unbounded 3DGS in VR, n=36 |
| **Super-Gaussian** | 2608.04475 | IEEE VIS'26 | GS-based volumetric visualisation + editing **in VR** |
| **Hybrid Foveated Path Tracing with Peripheral Gaussians** | 2601.22026 | IEEE VR'26 | Foveated PT + peripheral GS for immersive anatomy |

Three consequences you should take seriously:

1. **"Foveated 3DGS in VR" is taken** — twice over, once by the 3DGS author's own group. Any version we build is a worse VRSplat, and a reviewer will name it in the first paragraph.
2. **Your Quest 3 cannot do the foveated version anyway.** Quest 3 has **no eye tracking** (that is Quest Pro — which is exactly why EyeNavGS used it). So the highest-value part of that idea is closed to you by hardware.
3. **Volumetric VR visualisation is also taken** (Super-Gaussian, IEEE VIS'26) — that closes Idea E from my earlier document too.

This is the single most useful thing I can tell you: *Q1 is not won by picking the hottest topic, it is won by picking a question that is still open and that you can answer completely.* Hot topics are where well-funded groups with 8×A100s already are.

---

## 2. The revised recommendation

> ### RayPort — *The Portability Tax of Real-Time Volume Rendering: Five Programming Models × Three GPU Microarchitectures*

**One sentence:** implement the *same* GPU volume raycaster (the canonical real-time graphics kernel, and the one CGVR Unit IV is really about) in CUDA C, OpenACC, MPI, Numba and portable SIMD, run it on three different NVIDIA microarchitectures, and quantify **not just the performance you lose but the programmer effort it costs to get there** — then fit and validate a model that predicts both.

**Why this is the right bet for you specifically**

| Your constraint | How RayPort turns it into an advantage |
|---|---|
| Must cover PAGP I–V *and* CGVR I–V | This is the only design that covers **every unit of both syllabi with no filler**. See §3. |
| 8 GB VRAM (memory-starved) | Volume rendering is **cache/texture-bandwidth-bound, not VRAM-hungry** — it runs beautifully in 8 GB. Meanwhile the 8 GB limit becomes a *findings* axis vs the 16 GB T4/P100. |
| One laptop GPU only | **Free multi-architecture diversity:** 3070 Ti (Ampere) locally + **Colab T4** (Turing, free) + **Kaggle P100** (Pascal, ~30 GPU-h/week, free). Three real microarchitectures for ₹0. |
| No HPC cluster | MPI on **one node, 2–8 ranks** is legitimate and sufficient — you decompose the *image*, not the volume. Say so explicitly in the paper. |
| Quest 3 | Used for the **demo and the VR framing**, not for the contribution. It makes the EL presentation memorable without betting the paper on a contested result. |
| 16 weeks, 3 people | Breadth, not genius. Five small implementations (~300 lines each) + one rigorous harness. Nothing here needs a research insight at 3 a.m. |

**The contribution, stated the way a reviewer wants to read it** — revised after the literature survey, which found that effort *has* been measured before (Memeti et al. 2017, line-count only, on HPC stencils) and that octree skipping is *not* the state of the art (Rauter et al., IEEE VIS 2024, distance maps are). See [Literature_Survey_RayPort.md](Literature_Survey_RayPort.md) §0 for the full reasoning.

1. A **like-for-like implementation** of one non-trivial, bandwidth-bound graphics kernel across five programming models, with a published equivalence check (same image, declared tolerance, from all five).
2. An **effort-vs-efficiency characterisation** across three microarchitectures, using a composite instrument (LOC via `cloc`, published distinct-concept list, commit-timestamped hours) and reported under **both** Pennycook's metric and Marowka's portability-efficiency form — extending Memeti's line-count-only stencil result to a real-time graphics kernel and a *modelled* result.
3. A **validated predictive model** of achievable efficiency from (microarchitecture × programming model × volume size × ESS technique), tested on held-out configurations, plus a practitioner decision table.
4. **The ESS-portability finding (new):** which of octree vs distance-map empty-space skipping degrades least when ported — a graphics-flavoured result that also makes the paper welcome at a graphics venue.

**What we explicitly do NOT claim** — put this in the paper; it is unusual at undergraduate level and it buys real credibility:
not a novel ESS algorithm (Rauter et al.), not the first effort measurement (Memeti et al.), not a new portability metric (Pennycook / Marowka), not motion-to-photon latency.

**Why it is still publishable:** the metric and the effort proxy exist, but nobody has *modelled* the abstraction cost for a bandwidth-bound graphics kernel across microarchitectures and ESS variants, and nobody has asked which acceleration technique *survives porting*. You cannot be scooped on a measurement, and the model — not the numbers — is the contribution.

**Honest odds:** completion ~85%. Submission to a Q1 venue ~75%. Acceptance at a Q1 venue ~35–45% on first submission, higher after one revision round. Nothing is "for sure" — see §9 for why, and for the ladder that makes this a strong outcome even if the Q1 acceptance lands after you graduate.

---

## 3. Syllabus coverage (your viva cheat-sheet)

Put this table on slide 4. Do not make the examiner infer coverage.

| Unit | Topic | Where it lives in RayPort |
|---|---|---|
| **CGVR I** | OpenGL pipeline, state machine, primitives/attributes, RGB colour, display lists | The presentation layer: every backend writes into an OpenGL texture / VBO; you show the state-machine transitions explicitly |
| **CGVR II** | Event-driven input, menus; VR trackers, navigation | Orbit/zoom interaction, transfer-function editor UI; Quest 3 controller pose via OpenXR |
| **CGVR III** | Line/circle/fill algorithms, viewing pipeline, window→viewport, clipping | 2D slice views + the transfer-function histogram widget, drawn by your own raster primitives; window→viewport maths for the VR eye buffers |
| **CGVR IV** | 3D transforms, projections, 3D clipping; **visible-surface detection**: z-buffer, scan-line, depth-sort, **BSP**, **octree**; back-face | This **is** the kernel. Ray casting is direct visible-surface determination; you implement **octree empty-space skipping** and compare against the dense path; z-buffer path exists via the OpenGL reference renderer |
| **CGVR V** | Object appearance, kinematics (homogeneous matrices), collision, force computation, viewing the 3D world | Transfer functions = object appearance; the camera rig is a homogeneous-transform hierarchy; optional: collision-probe forces in the VR viewer |
| **PAGP I** | Quantitative principles, measuring/reporting performance, Amdahl, energy | The entire methodology: roofline, speedup definitions, `nvidia-smi` energy sampling, statistical reporting |
| **PAGP II** | SMP performance, DSM, synchronisation, memory consistency | MPI multi-rank scaling on one node; atomics in the octree build; a measured barrier/atomic cost micro-benchmark |
| **PAGP III** | SIMD ISA extensions, GPU arch, warps, CUDA model, **memory hierarchy: registers/local, shared, constant, texture/surface** | The literal core: the volume is a **3D texture** (the syllabus's "texture memory"), the octree in **constant memory**, tiles in **shared memory**. Plus the Apple-to-Apple across Pascal/Turing/Ampere |
| **PAGP IV** | Decomposition, task/interaction characteristics, mapping, load balancing, interaction overhead; **MPI**: topologies, overlap comm with compute, collectives, groups/communicators | Image-space decomposition across ranks (rows→ranks), `Isend`/`Irecv` overlap, `MPI_Allreduce` reduction, custom communicators per viewport |
| **PAGP V** | OpenACC: compute constructs, data environment, loop-level parallelism, kernels vs parallel loops, three levels of parallelism, compiling; **applied GPU via PyTorch / TensorFlow / Numba** | Two full PAGP-V implementations (OpenACC and Numba) plus a PyTorch tensor version of the compositing/blending stage |

**Nothing is bolted on.** That is the point of choosing this design.

---

## 4. The implementation matrix

| # | Model | Microarchitecture | Owns | Notes |
|---|---|---|---|---|
| 1 | **CUDA C** | 3070 Ti (Ampere, 8 GB) | reference kernel | `__ldg`, texture object for the volume, `__constant__` octree |
| 2 | **CUDA C** | Colab T4 (Turing, 16 GB) | same binary, new arch | shows feature-gap effects (no TF32, smaller L2) |
| 3 | **CUDA C** | Kaggle P100 (Pascal, 16 GB) | same binary | HBM2, no tensor cores, weak FP16 — a genuinely different design point |
| 4 | **OpenACC** | 3070 Ti + T4 (via `nvc`, WSL2) | directive-based | `!$acc kernels` vs `!$acc parallel loop` is a *measured comparison*, not a claim |
| 5 | **MPI (4–8 ranks)** | laptop CPU | distributed image | rows→ranks, `Isend`/`Irecv` overlap, `Allreduce` |
| 6 | **Numba `@cuda.jit`** | 3070 Ti | Python GPU | PAGP-V requirement; measure the compile+runtime overhead honestly |
| 7 | **Portable SIMD (Highway)** | laptop CPU | CPU ceiling | answers "how far without a GPU at all?" |
| 8 | *(optional)* **PyTorch tensor ops** | 3070 Ti | blending stage only | PAGP-V; lets you quote the "framework tax" |

**Kernel spec (freeze this in week 1, do not grow it):** trilinear-sampled direct volume rendering, front-to-back compositing, a 1-D transfer function, and **empty-space skipping in two variants — octree and volumetric distance maps** (octree is the syllabus's structure; distance maps are the SOTA baseline per Rauter et al., VIS 2024, open code `CalamityMichL/DVR_ESS_PDM`). One 3-D texture, one 256³–512³ volume. Roughly 300 lines per implementation. If a feature isn't in that sentence, it isn't in the project.

**Status (updated):** both ESS variants are now implemented and verified bit-exact on CPU and CUDA — distance maps (F22) and a 2-level octree (F25). All four ESS modes (dense, brick, octree, dm) are exact.

> Cost note: adding the distance-map path is cheap because it shares the CUDA/OpenACC/MPI/Numba/SIMD plumbing with the octree path — it is a second *inner loop*, not a second study. And it converts the biggest reviewer objection ("octree ESS is outdated") into a second contribution.

**Independent variables:** volume size (128³/256³/512³) · image plane (512²/1024²/2048²) · step size · **ESS technique (dense / octree / distance maps)** · (MPI) rank count · (CUDA) block dim 64/128/256/512.

**Dependent variables:** MTPL (million texel-lookups/s), ms/frame, achieved bandwidth vs roofline, occupancy, `L1/TEX` hit rate and bank conflicts (`ncu`), J/frame via `nvidia-smi` sampling, plus the three effort metrics.

---

## 5. Repos — verified, and what you take from each

All existence/activity verified against the GitHub API on 18 Nov 2026.

| Repo | ★ | Last push | Licence | What you take |
|---|---|---|---|---|
| [`NVIDIA/cuda-samples`](https://github.com/NVIDIA/cuda-samples) | 9,768 | 2026-11-04 | NVIDIA BSD-3-style | **`Samples/5_Domain_Specific/volumeRender`** — your starting CUDA kernel and transfer function. This single sample is 60% of the kernel work. |
| [`Kitware/VTK`](https://github.com/Kitware/VTK) | 3,235 | 2026-11-15 | BSD-3-Clause | `Rendering/Volume/`, `Rendering/OpenGL2/` + DICOM/NIfTI readers. Cross-check that your images match a production renderer. |
| [`google/highway`](https://github.com/google/highway) | 5,985 | 2026-11-17 | Apache-2.0 | Portable SIMD (rung 7) with runtime dispatch, so one build covers SSE4→AVX-512 |
| [`numba/numba`](https://github.com/numba/numba) | 11,215 | 2026-11-16 | BSD-2-Clause | `@cuda.jit` (rung 6) |
| [`mpi4py/mpi4py`](https://github.com/mpi4py/mpi4py) | 934 | 2026-11-17 | BSD-3-Clause | Collectives + non-blocking comm (rung 5) |
| [`mrdoob/three.js`](https://github.com/mrdoob/three.js) | 118,750 | 2026-11-17 | MIT | Fallback WebXR viewer *if* the native OpenXR path stalls — see §10 risk R4 |
| [`KhronosGroup/OpenXR-SDK`](https://github.com/KhronosGroup/OpenXR-SDK) | 1,168 | 2026-10-16 | Apache-2.0 | Loader for a native stereo viewer on Quest 3 |
| [`inviwo/inviwo`](https://github.com/inviwo/inviwo) | 531 | 2026-11-17 | BSD-3-Clause ✔ | Steal the UX of a transfer-function editor; do not depend on it |
| [`muellermichel/Hybrid-Fortran`](https://github.com/muellermichel/Hybrid-Fortran) | 141 | 2023-05-17 | LGPL-3.0 ✔ | *Structure only* for the CUDA↔OpenACC comparison (LGPL: imitate, never paste) |
| [`NVIDIA/cccl`](https://github.com/NVIDIA/cccl) | 2,569 | 2026-11-07 | Apache-2.0 (LLVM exc.) | Thrust/CUB if you need a scan in the octree build |

**Data:** generate volumes **procedurally from SDFs** (you control fill-ratio — your key independent variable) and validate realism on one public CT/MRI set. Do not let data acquisition become a dependency.

---

## 6. 16-week plan with go/no-go gates

| Wk | Work | Gate (if red, act — don't drift) |
|---|---|---|
| 1 | All three do the `cuda-samples/volumeRender` tutorial independently. Freeze the kernel spec. Repo + CMake + `cloc`/`tokei` in CI. | **G1:** the sample renders on all 3 machines |
| 2 | CUDA reference + dense path; OpenGL display of the output buffer; image-diff harness | **G1b:** image matches VTK reference within tolerance |
| 3 | Octree build (CPU first) + empty-space skip; correctness vs dense path | Octree gives identical image on a dense volume |
| 4 | GPU octree build (`__constant__`, atomics); `ncu` baseline profile captured | Profile complete: roofline point identified |
| 5 | **Colab T4 + Kaggle P100 runs automated** (notebook → CLI, same binary) | **G2:** all three architectures producing comparable numbers |
| 6 | MPI implementation (2/4/8 ranks) + overlap experiment | **G2b:** MPI image identical to CUDA image |
| 7 | OpenACC via WSL2 + NVIDIA HPC SDK (`nvc -acc -Minfo=accel`) | **G3 — the hard gate.** If OpenACC isn't working by end of wk 7, drop it and document why; do not burn weeks 8–12 on toolchain |
| 8 | Numba implementation + Highway SIMD | All 5–7 rungs runnable from one command |
| 9 | **Full experiment matrix, first pass.** Lock clocks / log thermal state (see §8) | Numbers reproducible across 3 repeats |
| 10 | Fit the effort-vs-performance model; validate on a held-out configuration | **G4:** the model predicts, not just describes |
| 11 | Quest 3 stereo viewer (OpenXR or three.js/WebXR) — demo only | Viewer runs at ≥72 Hz on Quest Link |
| 12 | Paper draft v1 (all sections, all figures) | Complete draft exists — imperfect is fine |
| 13 | Paper v2; internal review; arXiv preprint posted | **Submission-ready PDF** |
| 14 | EL presentation + rehearsals; backup demo video | Two clean timed run-throughs |
| 15–16 | Submit; buffer for the examiner's feedback; archive raw logs (Zenodo/OSF) | Submission confirmation captured |

**Buffer policy:** you will lose 2 weeks to toolchains. Weeks 7 and 15–16 are the built-in slack. Protect them by not growing the kernel spec in §4.

**Division of labour** (swap in week 2 if it doesn't fit your actual strengths — do the tutorial together first, *then* assign)

| | Owns | Also owns |
|---|---|---|
| **Yuva T** | CUDA (all 3 archs), OpenACC, `ncu` profiling, memory-hierarchy experiments | §Experiments, §Results figures |
| **Sanvi H S** | MPI, Numba, Highway, scaling experiments, statistics (`R`/`pandas`), reproducibility packaging | §Methodology, §Threats to validity, artifact release |
| **Yadamreddy Navaneeth** | OpenGL display layer, Quest 3 OpenXR/WebXR viewer, transfer-function editor, all figures and the demo video | §Background/related work, presentation deck |

All three write. Rotate the lead author per section. **Recruit your project guide as co-author in week 1** — a journal submission from three undergraduates with no faculty co-author looks unserious to an editor, and you need a signature for APC/research-cell funding anyway.

---

## 7. Repo skeleton

```
rayport/
├── README.md                  # one-command reproduce, hardware table, licence audit
├── CMakeLists.txt
├── spec/
│   ├── kernel_spec.md         # FROZEN week 1
│   ├── effort_metric.md       # concept list, LOC protocol, hour protocol
│   └── run_matrix.yaml        # single source of truth for all experiments
├── kernels/
│   ├── cuda/{volume.cu, octree.cu, composite.cu, kernels.h}
│   ├── openacc/volume_acc.cpp        # requires nvc, WSL2
│   ├── mpi/volume_mpi.cpp            # rows->ranks, Isend/Irecv
│   ├── numba/volume_numba.py
│   ├── simd/volume_hwy.cpp           # google/highway
│   └── torch/blend_torch.py
├── host/
│   ├── glview/                       # OpenGL display + TF editor (CGVR I/II/III)
│   ├── xr/                           # Quest 3 stereo viewer (OpenXR or WebXR)
│   └── cli/                          # unified benchmark driver
├── data/  procgen/                   # SDF -> volume; fill-ratio is an IV
├── experiments/                      # one dir per run, manifest + raw CSV + logs
├── analysis/                         # fit_model.py, plots, roofline
└── docs/  paper/                     # LaTeX, figures, EL slides
```

Non-negotiable conventions: one `run_matrix.yaml` drives everything; **every** run writes a manifest (`git sha`, driver/CUDA versions, clocks, temperature, GPU model); never hand-edit a results CSV.

---

## 8. Threats to validity — the section that decides your reviewers

Performance papers live or die here, and at undergraduate level it is where 90% of rejections come from. Pre-empt all five:

1. **Laptop thermal throttling.** A 3070 Ti *Laptop* will clock down. Fix GPU clocks (`nvidia-smi -lgc`), report the temperature and clock at start/end of each run, and re-run any trial where clocks moved >5%. This is the #1 silent killer of credibility for laptop-based papers.
2. **MIG/other tenants.** Colab and Kaggle are shared — a VM's neighbours change your bandwidth. Run each configuration ≥5 times on ≥2 different sessions; report the spread, not the best.
3. **Statistical honesty.** ≥30 reps, median + IQR, and a non-parametric test for comparisons. Never quote "best of N".
4. **Baseline fairness.** All rungs must use the *same* volume, step size, image size, and transfer function, and must produce the *same* image. Publish that equivalence check — it is the single most persuasive table in the paper.
5. **Overclaiming.** Never say "CUDA is N× faster than OpenACC" without "on an Ampere 8 GB laptop GPU, at 256³, with this kernel". Absolute claims are what get a paper torn apart.

---

## 9. Venues, money, and the honest timeline

Quartiles move every year and depend on the *category*, so verify the current JCR/Scimago listing for the exact category before you commit. Ranked by realistic fit:

| Venue | Type | Why it fits | Reality check |
|---|---|---|---|
| **IEEE Access** | Journal, broad Q1/Q2 | Accepts systems + measurement + reproducibility; fast first decision (often 4–8 weeks) | APC ~US$1,800–2,000. Multidisciplinary, so "Q1" needs the right category |
| **IJHPCA** (SAGE) | Journal, Q1 | Best *thematic* home for performance-portability work | Needs strong HPC framing; laptop hardware will be questioned — answer with the 3-architecture design |
| **The Visual Computer** (Springer) | Journal, Q2-ish | Graphics scope, no APC on the subscription route | Slower; strong fit for the CGVR half |
| **Computers & Graphics** (Elsevier) | Journal | Graphics systems scope | No APC (subscription); moderate selectivity |
| **Journal of Real-Time Image Processing** (Springer) | Journal | Real-time rendering performance | Good fit for the "real-time" claim |
| **MDPI** (*J. Imaging*, *Applied Sciences*, *Electronics*) | Journal | Fast (2–4 weeks first decision), graphics/imaging scope | APC CHF ~1,800–2,700 and **prestige varies by committee** — check whether your department counts MDPI before paying |
| **ICVGIP** | Conference, Scopus | India's flagship vision/graphics conference; RVCE-adjacent, realistic, cheap | Lower "Q1" prestige but a real, respectable, achievable publication |
| **arXiv (cs.GR / cs.DC)** | Preprint | Establishes priority, free, citable, expected practice | Do this in week 13 regardless of where you submit |

**Timeline reality, stated plainly:** first decision typically 6–12 weeks; a revision adds 6–12 weeks; acceptance 3–9 months after submission is *normal*. If you submit in week 15, acceptance lands after your final semester. So:

- Confirm **now** what your department actually requires: a *submission acknowledgement*, a *communicated* status, or *acceptance*? This single fact should drive your whole schedule. Most departments accept "submitted + preprint + proof".
- Ask the **RVCE research cell** about APC support / seed grants in week 1 — before you fall in love with IEEE Access.
- **Never** submit to a journal that emailed you first, or that quotes a decision in 3 days. Verify it on Scimago and in JCR. A predatory "Q1" costs you more credibility than no publication.

**On "for sure":** nobody can promise a Q1 acceptance for a 16-week undergraduate project — acceptance rates are 20–30% and reviewers are unpredictable. What you *can* control is that the work is complete, reproducible, honestly analysed and submitted to a real Q1 venue, with a preprint up. That combination is a strong B.E. outcome and a genuine line on a résumé or a grad-school application, whatever the editor decides.

---

## 10. Risk register

| # | Risk | L | I | Mitigation |
|---|---|---|---|---|
| R1 | OpenACC toolchain (NVIDIA HPC SDK = Linux/WSL2 only) eats 3 weeks | **H** | M | Gate G3 at week 7: drop OpenACC, document it, run 4 models not 5. The paper survives |
| R2 | Laptop thermal throttling invalidates numbers | **H** | **H** | Lock clocks; log temp/clock every run; re-run outliers; report the protocol (§8.1) |
| R3 | Colab/Kaggle variance across sessions | H | M | ≥5 runs on ≥2 sessions; report spread; treat architecture comparisons as *trends*, not exact ratios |
| R4 | OpenXR native viewer on Quest 3 via Link is fiddly | M | M | Fall back to three.js + WebXR (Quest Browser) — 2 days, not 2 weeks. The viewer is a demo, not the contribution |
| R5 | Scope creep into fancier rendering | **H** | **H** | The kernel spec in §4 is frozen. New ideas go in "future work", not in the code |
| R6 | "This is just a benchmark" reviewer objection | M | **H** | Lead with the *model* and the *effort metric*, not the numbers. Frame as "we quantify a quantity the literature declares unquantifiable" |
| R7 | No faculty co-author → desk rejection | M | **H** | Recruit the guide in week 1 |
| R8 | APC unaffordable | M | M | Apply to the research cell in week 1; keep a no-APC subscription journal (The Visual Computer / C&G) as plan B |

---

## 11. Using the Quest 3 well (without betting the paper on it)

The headset earns its place in three ways, none of which is the contribution:

1. **The demo.** Stereo volume rendering of a real CT scan, controller-driven transfer-function editing, 90 Hz. In an EL presentation this is worth more than any slide.
2. **Syllabus evidence.** CGVR Units I, II, IV and V become first-person demonstrable rather than claimed.
3. **A latency slide.** Measure app-side frame time at 72/90/120 Hz refresh via OpenXR frame timing and show where the budget goes. **Do not claim motion-to-photon latency** — over Quest Link that is dominated by the compositor and the link, and you cannot measure it from inside your app. Scoping this out explicitly, on a slide, reads as maturity; getting caught overclaiming reads as the opposite.

---

## 12. Do this in the next 7 days

1. **Confirm the department's publication requirement** (submission vs acceptance vs communicated) — it changes the schedule.
2. **Recruit your guide as co-author** and ask the research cell about APC support.
3. Each of you, independently: build and run `cuda-samples` → `Samples/5_Domain_Specific/volumeRender` on the 3070 Ti. Gate **G1**.
4. Verify the GPU is actually usable: `nvidia-smi` for VRAM/compute capability, and confirm `ncu` launches (it often needs admin on Windows laptops).
5. Spin up one Colab T4 and one Kaggle P100 session and run anything CUDA — just to confirm your account has GPU access *before* you depend on it.
6. Freeze `spec/kernel_spec.md` and commit it. Everything after that is execution.

---

### Cross-reference

The six original ideas, the full verified repo table, licence traps and the EL slide skeleton are in [Project_Ideas_PAGP_CGVR.md](Project_Ideas_PAGP_CGVR.md). That document is still useful for the EL slide structure (§8) and the environment setup (§7); its *recommendation* is superseded by this file, for the reasons in §1.
