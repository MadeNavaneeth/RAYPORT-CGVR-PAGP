# RayPort — Literature Survey (20 core papers) and Q1 Positioning

**Team:** Yuva T · Sanvi H S · Yadamreddy Navaneeth — CSE, RVCE Bengaluru
**Companion to:** [Project_Spec_RayPort.md](Project_Spec_RayPort.md)
**Every paper below was retrieved live from arXiv on 18 Nov 2026.** Titles, authors, venue notes and IDs are as returned by the API — not from memory. Two papers are weakeners for our framing (§0.2), and I've said so plainly rather than hiding them.

**Update (Nov 2026):** a second wave of 15 papers (2025–2026) is surveyed in
[Literature_Survey_RayPort_2026_Addendum.md](Literature_Survey_RayPort_2026_Addendum.md),
including a named statement of the effort–portability gap (Marowka 2026), cross-domain
corroboration of the realisation law (Pei/Tian/Wen 2026), and the 2026 primitive pivot
(ESVR, OpenVDB-Gaussian, Lossless-INR). Read the addendum after this file.

---

## 0. Three findings that change the plan

### 0.1 The "effort" axis is NOT virgin territory — but it is thin, and that's good news

**Memeti, Li, Pllana, Kolodziej & Kessler (2017)**, *"Benchmarking OpenCL, OpenACC, OpenMP, and CUDA: programming productivity, performance, and energy consumption"* (arXiv:1704.05316) already did the thing I told you was novel. They compare four models on **productivity, performance and energy**, and they even built a tool (**CodeStat**) that measures *"the percentage of code lines that was required to parallelize the code using a specific framework."*

So: **we cannot claim to be the first to quantify programmer effort.** If we do, a reviewer who knows this paper rejects us in one line, and they'd be right.

What survives as our delta — and it is a real one:

| Memeti et al. 2017 | RayPort |
|---|---|
| Stencil/SPEC/Rodinia **microbenchmarks** | A **real-time graphics kernel** (texture-bound DVR with transfer-function-dependent, data-dependent branching) |
| OpenCL, OpenACC, OpenMP, CUDA | CUDA, OpenACC, **MPI**, **Numba**, SIMD — includes a *Python* effort regime, which Memeti does not touch |
| Xeon + one GPU / Xeon Phi | **Three NVIDIA microarchitectures** (Pascal, Turing, Ampere), two of them free cloud |
| Reports effort as **% of lines** | Effort as a **composite instrument** (LOC via `cloc`, distinct-concept count, commit-timestamped hours) with the protocol published |
| Reports numbers; **does not model** | Fits and **validates a predictive model** on held-out configurations |
| Fixed algorithm | Adds a second axis: **which empty-space-skipping technique ports best** |

Reframe the contribution language from *"nobody has quantified this"* → *"effort has been quantified only as line-count, only for HPC stencils, and never modelled predictively; we extend it to a real-time graphics kernel across five models and three microarchitectures, and we validate a model rather than reporting a table."* That is honest and still publishable.

### 0.2 Our empty-space skipping is not state of the art — and that's fixable

**Rauter, Zimmermann & Zeilinger (IEEE VIS 2024)**, *"Accelerating Transfer Function Update for Distance Map based Volume Rendering"* (arXiv:2407.21552) describes **volumetric distance maps** as *"the currently fastest known technique"* for empty-space skipping, and their contribution is making the distance-map rebuild cheap when the transfer function changes (up to 30× faster rebuild). **Code is public:** `github.com/CalamityMichL/DVR_ESS_PDM`.

Consequence: if we build only an **octree** skipper and claim it as our acceleration, a graphics reviewer says "octree ESS is 2010-era; distance maps are faster and are the baseline you should have used."

**Fix (cheap, and it strengthens the paper):** implement **both** octree and distance-map skipping, and make the comparison a *second axis* of the study. Now the paper answers a question with two answers:
- Which ESS technique is fastest? (graphics answer — they already know it's distance maps)
- **Which ESS technique survives porting across programming models and microarchitectures with the least loss?** (our answer — genuinely unmeasured)

That is a much better paper than either half alone, and it turns a weakness into the contribution.

### 0.3 The metric we planned to use is contested

**Marowka (2024)**, *"Portability Efficiency Approach for Calculating Performance Portability"* (arXiv:2407.00232) argues that researchers routinely misuse *application efficiency* when computing performance portability, producing results that *"do not make sense"* and violate the metric's own definition — and proposes an alternative (**portability efficiency**).

**Action:** don't invent a metric. Use **Pennycook's** metric, cite **Marowka's** critique, and *report both* the application-efficiency and portability-efficiency forms so a reviewer can't accuse you of the error. Two extra columns in one table buys a lot of credibility.

---

## 1. The 20 core papers

Grouped by the role each plays in our paper. **Read order = number order.**

### Theme A — Performance portability: the metric and its critique (4)

| # | Paper | Venue / ID | What it establishes | Role for us |
|---|---|---|---|---|
| 1 | **Pennycook, Sewall & Lee** — *A Metric for Performance Portability* | PMBS'16 · arXiv:1611.07409 | Defines PP as the harmonic mean of application efficiency across platforms; replaces vague claims with one number | **Our primary metric.** Adopt verbatim, cite as the definition |
| 2 | **Marowka** — *Portability Efficiency Approach for Calculating Performance Portability* | arXiv:2407.00232 (2024) | Shows the common misuse of application efficiency in PP computation; proposes portability efficiency | **Methodological shield.** Report both forms |
| 3 | **Rangel, Pennycook, Pope, Frontiere, Ma & Madananth** — *A Performance-Portable SYCL Implementation of CRK-HACC for Exascale* | P3HPC'23 · arXiv:2310.16122 | PP = 0.96 with code divergence ≈ 0; shows targeted specialisation improves PP without hurting productivity | The **best-practice exemplar** we benchmark our methodology against |
| 4 | **Hollman, Lelbach, Edwards, Hoemmen, Sunderland & Trott** — *mdspan in C++: A Case Study in the Integration of Performance Portable Features into International Language Standards* | P3HPC'19 · arXiv:2010.06474 | Zero-overhead abstraction as the route to portability | **Discussion**: why abstraction cost is a *language design* problem, not just a compiler problem |

### Theme B — Effort / productivity in practice (the direct prior art) (5)

| # | Paper | Venue / ID | What it establishes | Role for us |
|---|---|---|---|---|
| 5 | **Memeti, Li, Pllana, Kolodziej & Kessler** — *Benchmarking OpenCL, OpenACC, OpenMP, and CUDA: programming productivity, performance, and energy consumption* | arXiv:1704.05316 (2017) | Compares 4 models on productivity + performance + energy; CodeStat measures % of lines needed to parallelise | **The closest prior work. Cite first, in the introduction.** Then state our delta (§0.1) |
| 6 | **Godoy et al.** — *Evaluating performance and portability of high-level programming models: Julia, Python/Numba, and Kokkos on exascale nodes* | HIPS@IPDPS'23 · arXiv:2303.06195 | Julia/Numba/Kokkos vs C/OpenMP/CUDA/HIP; explicitly comments on productivity and PP metrics | **Direct template** for how to combine a productivity discussion with PP numbers |
| 7 | **Oyarzun, Mira & Houzeaux** — *Performance assessment of CUDA and OpenACC in large scale combustion simulations* | arXiv:2107.11541 (2021) | CUDA up to **2× faster than OpenACC** where memory reuse is high; **similar performance where memory reuse is minimal** | **This is our hypothesis, already supported.** DVR is memory-reuse-poor → we predict a small OpenACC tax. Cite as motivation, then test it |
| 8 | **Yin, Ibrahim, Del Ben, Deslippe, Chan & Yang** — *GPU acceleration of non-equilibrium Green's function calculation using OpenACC and CUDA FORTRAN* | arXiv:2505.19467 (2025) | "OpenACC is easy to use; CUDA Fortran provides more advanced control" — and that control buys measurable performance | **The effort-vs-control trade-off** stated by practitioners. Quote it |
| 9 | **Morgan, Variansyah, Cuneo, Palmer & Niemeyer** — *Performance Portable Monte Carlo Neutron Transport in MCDC via Numba* | CiSE 27(1) 2025 · arXiv:2409.04668 | One codebase runs as pure Python / compiled CPU / compiled GPU via Numba; compares favourably against production C++ | **Legitimises the Numba rung.** Without this, a reviewer says Python-on-GPU isn't serious |

### Theme C — OpenACC vs CUDA: where the abstraction costs you (4)

| # | Paper | Venue / ID | What it establishes | Role for us |
|---|---|---|---|---|
| 10 | **Calore, Gabbana, Kraus, Schifano & Tripiccione** — *Performance and Portability of Accelerated Lattice Boltzmann Applications with OpenACC* | CCPE · arXiv:1703.00186 | OpenACC+MPI vs CUDA vs OpenCL on one algorithm across CPUs and GPUs; quantifies the cost of portable programming | **Closest methodological ancestor** for the OpenACC rung. Multi-node too — ours is single-node, say so |
| 11 | **Lashgar, Majidi & Baniasadi** — *IPMACC: Open Source OpenACC to CUDA/OpenCL Translator* | arXiv:1412.1127 (2014) | Builds an OpenACC→CUDA translator specifically to *expose* OpenACC's limitations vs hand-tuned CUDA | **Mechanism explanation.** Use it to say *why* our OpenACC numbers look the way they do |
| 12 | **Ruzicka, Asch, Meneses, Rampp & Laure** — *A Study of Performance Portability in Plasma Physics Simulations* | CARLA'24 · arXiv:2411.05009 | Kokkos and OpenMP give good out-of-the-box PP even on H100/MI300A; Kokkos is broadest | **The "framework" counterpoint** to our "directive" approach — Discussion material |
| 13 | **Mametjanov & Norris** — *Software Autotuning for Sustainable Performance Portability* | arXiv:1309.1894 (2013) | Argues autotuning is what makes portability *sustainable* rather than a one-off porting effort | **Future-work hook**: our model predicts, autotuning closes the last gap |

### Theme D — The kernel: direct volume rendering and empty-space skipping (5)

| # | Paper | Venue / ID | What it establishes | Role for us |
|---|---|---|---|---|
| 14 | **Rauter, Zimmermann & Zeilinger** — *Accelerating Transfer Function Update for Distance Map based Volume Rendering* | **IEEE VIS 2024**, pp.171–175 · arXiv:2407.21552 | Volumetric **distance maps** are the fastest known ESS; partitioned distance maps cut rebuild cost up to 30× | **Our SOTA baseline** (open code). Axis 2 of the study |
| 15 | **Zellmann** — *Comparing Hierarchical Data Structures for Sparse Volume Rendering with Empty Space Skipping* | arXiv:1912.09596 (2019) | Directly compares k-d trees, BVHs and uniform grids for ESS; asks whether a build-vs-render trade-off exists | **Our other baseline**, and the template for an ESS comparison paper |
| 16 | **Herzberger, Hadwiger, Krüger, Sorger, Pfister, Gröller & Beyer** — *Residency Octree: A Hybrid Approach for Scalable Web-Based Multi-Volume Rendering* | **IEEE TVCG** (VIS'23) · arXiv:2309.04393 | Decouples octree residency from spatial subdivision; out-of-core multi-volume; WebGPU | **The "octree is not dead" citation** — rescues octree as a legitimate choice |
| 17 | **Morrical, Usher, Wald & Pascucci** — *Efficient Space Skipping and Adaptive Sampling of Unstructured Volumes Using Hardware Accelerated Ray Tracing* | **IEEE VIS 2019** short · arXiv:1908.01906 | HW ray-tracing cores for space skipping; up to 7× over a reference ray marcher | **Future work / Discussion**: our rasterisation-free path vs RT-core traversal |
| 18 | **Zellmann, Jaros, Amstutz & Wald** — *GPU Volume Rendering with Hierarchical Compression Using VDB* | arXiv:2504.04564 (2025) | NanoVDB hierarchical compression as a near drop-in replacement for 3D-texture renderers; cuts memory | **The bandwidth argument.** Perfect evidence that our kernel is memory-bound — i.e. why the memory hierarchy matters |

### Theme E — Scale-out and the memory model (2)

| # | Paper | Venue / ID | What it establishes | Role for us |
|---|---|---|---|---|
| 19 | **Hassan, Fluke & Barnes** — *A Distributed GPU-based Framework for real-time 3D Volume Rendering of Large Astronomical Data Cubes* | PASA · arXiv:1205.0282 | Distributed ray-casting + volume bricking across 64 nodes / 128 GPUs; **image-space and data-space decomposition both used** | **Precedent for our MPI rung.** Shows distributed DVR is a real, established thing — we are not inventing it |
| 20 | **Checconi, Tithi & Petrini** — *Ridgeline: A 2D Roofline Model for Distributed Systems* | arXiv:2209.01368 (2022) | Extends roofline with a network ceiling for distributed systems | **Required for the MPI rung**: a plain roofline can't explain MPI results; Ridgeline can |

### Reserve list (have these in your back pocket; cite as needed → 25–30 refs)

- **Ghane, Larkin, Shi, Chandrasekaran & Cheung** — *Power and Energy-efficiency Roofline Model for GPUs*, arXiv:1809.09206 — for the J/frame axis.
- **Leinhauser et al.** — *Metrics and Design of an Instruction Roofline Model for AMD GPUs*, arXiv:2110.08221 — if the achieved-bandwidth roofline is too coarse.
- **Morgan, Cuneo, Variansyah & Niemeyer** — *Enabling GPU Portability into the Numba-JITed MC/DC Code*, M&C 2025, arXiv:2501.05440 — Numba on NVIDIA **and** AMD; useful if you discuss vendor lock-in.
- **Jeon, Tang, Wang & Jeong** — *Super-Gaussian*, IEEE VIS 2026, arXiv:2608.04475 — VR volume visualisation. **Cite it** to show you know where the field moved, and to position classical DVR as the *portable* choice.
- **Sahistan et al.** — *A Query-Efficient Stochastic Volume Rendering Framework for Time-Varying Implicit Neural Volumes*, arXiv:2607.28047 — the "future work" foil: INR volumes break the 3D-texture assumption.
- **Czaja, Gallus, Wozna, Grygielski & Tao** — *Applying the Roofline model for Deep Learning performance optimizations*, arXiv:2009.11224 — methodological example.

---

## 2. The gap, as one paragraph you can adapt

> Performance portability is now measured rigorously: Pennycook et al. established a harmonic-mean metric that replaced qualitative claims with a scalar, and subsequent studies use it to compare SYCL, Kokkos, OpenMP and OpenACC on HPC applications. That literature, however, optimises for *hardware* portability and treats programmer effort as a footnote. The one study that instrumented effort directly — Memeti et al., measuring the share of lines needed to parallelise a kernel — did so on stencil microbenchmarks, using a single line-count proxy, and did not model its findings. Meanwhile the applications that most need portability advice are not stencils: real-time volume rendering is texture-bandwidth-bound, branches on data-dependent transfer functions, and must hold a frame deadline, so its portability behaviour cannot be inferred from stencil results. We therefore ask two questions the existing literature leaves open. First, for a real-time DVR kernel, what is the *cost of abstraction* per programming model — in achieved efficiency, and in effort — across three NVIDIA microarchitectures? Second, does that cost depend on the empty-space-skipping technique, which is the dominant algorithmic lever on a bandwidth-bound renderer and which recent work has advanced from hierarchical grids to volumetric distance maps? We answer both with a bit-identical, cross-validated five-model implementation, a composite effort instrument, and a predictive model validated on held-out configurations.

That paragraph now does four jobs: credits the metric work, credits the closest prior art *first*, explains why a graphics kernel is not a stencil, and states two falsifiable questions.

---

## 3. Revised contributions (replace §2 of the spec)

1. **A bit-identical five-model implementation of a real-time DVR kernel** — CUDA, OpenACC, MPI, Numba, portable SIMD — with a published equivalence check (all models produce the same image within a declared tolerance), and an explicit, published effort instrument (LOC via `cloc`, distinct-concept list, commit-timestamped hours).
2. **An effort-vs-efficiency characterisation across three microarchitectures**, reported under *both* Pennycook's metric and Marowka's portability-efficiency form, including the per-model diagnosis of which architectural feature the abstraction consumed.
3. **A validated predictive model** of achievable efficiency from (microarchitecture × programming model × volume size × ESS technique), tested on held-out configurations, plus a practitioner decision table.
4. **(New) The ESS-portability result:** which of octree vs distance-map skipping degrades least when ported — a graphics-flavoured finding that also gives the paper a natural home in a graphics venue, not only a performance venue.

**Explicitly NOT claimed** (say this in the paper — it protects you):
- We do not claim a novel ESS algorithm. Rauter et al. own that.
- We do not claim the first effort measurement. Memeti et al. own that.
- We do not claim a new portability metric. Pennycook and Marowka own that.
- We do not claim motion-to-photon latency in VR.

A "we do not claim" paragraph is unusual in an undergraduate paper and it buys enormous credibility with reviewers, because it shows you read the literature.

---

## 4. Citation map — where each paper goes

| Paper section | Citations |
|---|---|
| §I Introduction | **5 (Memeti — first sentence of related work)**, 1 (Pennycook), 14 (Rauter), + one sentence on 24 (Super-Gaussian) for currency |
| §II Background: DVR + ESS | 14, 15, 16, 17, 18, 19 |
| §III Methodology: models | 10, 11, 12, 13, 6, 9 |
| §IV Metrics | **1 (definition), 2 (critique), 3 (exemplar)** |
| §V Infrastructure (MPI, roofline) | 19, 20, + Ghane (energy) |
| §VI Results | 7 (the memory-reuse hypothesis we test), 10, 15, 14 |
| §VII Discussion: why abstraction costs | 4 (zero-overhead abstraction), 11 (translator mechanism), 8 (practitioner trade-off), 12 (framework alternative) |
| §VIII Threats to validity | 2 (metric validity), 3 (code divergence), 6 (productivity caveats) |
| §IX Future work | 13 (autotuning), 17 (RT cores), Sahistan (INR volumes), 4 |

**Coverage rule:** every one of the 20 must appear at least once. If a paper is cited but not discussed, delete the citation — padding is obvious to a reviewer.

---

## 5. Reading plan — 20 papers in 4 weeks, 3 people

Divide by theme so each of you owns a lane, then cross-brief in a 45-minute weekly meeting. Each person writes a **one-page brief per paper**: (a) problem, (b) method, (c) one number that matters, (d) how it constrains *our* design, (e) one weakness. Those briefs become the related-work section directly — do not re-read later.

| Week | Yuva (portability metrics + frameworks) | Sanvi (effort + models) | Navaneeth (DVR kernel + scale-out) |
|---|---|---|---|
| 1 | **1, 2, 3** | **5, 6** | **14, 15** |
| 2 | **4, 12** | **7, 8, 9** | **16, 17** |
| 3 | **13** + reserve (Ghane, Leinhauser) | **10, 11** | **18, 19, 20** |
| 4 | Consolidate: write §II–IV of related work together | | |

Non-negotiable: **paper 1 (Pennycook) and paper 5 (Memeti) must both be read by all three of you** in week 1. They define the metric and the closest competitor; misquoting either is the single fastest way to lose a reviewer's trust.

---

## 6. What actually separates accepted from rejected in this genre

Ranked by how often each is the actual reason a paper dies. Treat this as a pre-submission audit, not a suggestion.

| # | Reviewer expectation | Our answer | Status |
|---|---|---|---|
| 1 | **One falsifiable claim in the abstract**, testable from the figures | "The cost of abstraction is small for bandwidth-bound, reuse-poor kernels and grows with memory reuse" — falsifiable, and we test both sides | ☐ |
| 2 | **Equivalence evidence** — all implementations produce the same output | Declared-tolerance image diff across all 5 models, published as a table *and* as a figure | ☐ |
| 3 | **A model that predicts**, not a plot that describes | Fit on 70% of configurations, report error on the held-out 30% | ☐ |
| 4 | **Failure analysis** — where the model breaks, and why | e.g. "we over-predict on Pascal because…" — honest negative results raise acceptance probability | ☐ |
| 5 | **Statistical rigour** | ≥30 reps, median+IQR, non-parametric test, thermal/clock logging (§8 of the spec) | ☐ |
| 6 | **Reproducibility artifact** | One command, pinned versions, raw logs on Zenodo/OSF | ☐ |
| 7 | **Closest prior art credited first** | Memeti in the first paragraph of related work; Rauter for ESS | ☐ |
| 8 | **Practitioner takeaway** | A decision table: "if your kernel is X and your GPU is Y, expect Z% of CUDA performance from OpenACC" | ☐ |
| 9 | **Threats to validity** | Own section, laptop-throttling first | ☐ |
| 10 | **No overclaiming** | The "we do not claim" paragraph (§3) | ☐ |

**The three rejections you are most likely to receive, and the pre-emptive answer:**

1. *"This is a benchmark, not a contribution."* → Lead the abstract with the **model and the ESS-portability result**, not the numbers. Numbers are evidence; the model is the contribution.
2. *"The hardware is a laptop — these results don't generalise."* → Three microarchitectures, two of them datacenter-class (T4, P100), plus a declared-hardware table and an explicit generalisation caveat. Never claim beyond your three devices.
3. *"How is this different from Memeti et al.?"* → §0.1's table, in the paper, as a table.

---

## 7. Making the time valuable beyond one submission

You asked that the effort be worth it. Concretely:

- **The artifact outlives the paper.** A five-model, three-architecture, one-command benchmark for a real-time graphics kernel is reusable infrastructure. Release it properly (Zenodo DOI, tagged release) — that is a citable contribution in its own right and costs two days.
- **The effort instrument is reusable.** Publish the concept list and the protocol as a template so others can measure effort comparably. This is the most likely thing in the project to be cited by someone else.
- **Extend, don't slice.** The one temptation to resist: submitting a *graphics-venue* version (ESS comparison) and a *performance-venue* version (portability study) from the same data. That is salami slicing; it damages credibility and, if both are accepted, it can be retracted. **One comprehensive paper** is worth more than two thin ones. If the ESS result turns out strong enough to stand alone, publish that *second* with clearly different experiments — not the same numbers re-cut.
- **A second paper is legitimate only with new experiments.** The obvious follow-up is genuinely new work: the model predicts, then autotuning (paper 13) closes the predicted gap. That's a different study, not a re-cut.
- **The EL presentation is a by-product.** The same figures serve the course viva, the EL deck and the paper. Build each figure once, at publication quality (`matplotlib` with a fixed style file, vector output). Retrofitting figures is where weeks disappear.

---

## 8. Immediate actions (this week)

1. **All three read paper 1 and paper 5.** 90 minutes. Non-negotiable.
2. Rewrite the abstract with the moved contribution (§3) and the "we do not claim" paragraph. One paragraph, agreed by all three before any code is written — this prevents months of misaligned work.
3. Add the **distance-map ESS** path to the kernel spec and to the plan. This does **not** add a rung to the implementation matrix — ESS becomes a third axis (dense / octree / distance maps) inside each existing rung, so the marginal cost is one inner loop, not one new port.
4. Start the **effort log** on day one — a `LOGBOOK.md` with dated entries per person. It is your effort evidence, and you cannot reconstruct it later.
5. Set up a shared Zotero/BibTeX library with all 20 entries keyed by first author + year, so the paper never has a citation mismatch.
