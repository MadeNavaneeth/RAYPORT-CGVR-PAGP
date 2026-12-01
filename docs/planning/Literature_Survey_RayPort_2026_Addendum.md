# RayPort — Literature Addendum (2025–2026 wave): 15 new papers, gaps, and the path to perfection

**Companion to:** [Literature_Survey_RayPort.md](Literature_Survey_RayPort.md) (20 core papers, 18 Nov 2026) and [Project_Spec_RayPort.md](Project_Spec_RayPort.md)
**Date:** Nov 2026 · **Team:** Yuva T · Sanvi H S · Yadamreddy Navaneeth
**Method:** every entry below was retrieved live from arXiv in Nov 2026. Titles, authors and IDs are as returned by the API. Volume/page numbers are *not* verified against publisher records — verify before submission, per the convention in `docs/paper/refs.bib`.

## Why this document exists

The 20-paper survey closed the *state of the art as of late 2025*. The 2026 wave moved fast enough that three things changed, and this addendum captures them:

1. **Performance portability now has a 7-model empirical baseline** (Davis et al., ICS'25) and a **39-page critical review of productivity measurement** (Marowka 2026) that *explicitly* says no formal relationship between productivity and performance portability exists. That is the gap our effort rank-reversal closes — and we now have a named, citable statement of it.
2. **The "work removed ≠ time saved" phenomenon has been independently reproduced in three other domains** (3DGS, LLM token pruning, batched OT), one of which (Wen 2026) gives an **analytical bound**. Our realisation law is no longer a one-off graphics result; it is one instance of a general phenomenon, and we can now cite that.
3. **The field has moved away from grid-based ESS** toward primitive/neural representations (ESVR, OpenVDB Gaussians, Lossless-INR). This does **not** kill our second axis — it *re-positions* it: classical grid DVR is now the *portable* representation, and the question "which acceleration survives porting?" is more, not less, relevant. But we must say so explicitly.

**Bottom line for the paper:** the 2026 wave does not invalidate RayPort. It gives us (a) a citable statement of the exact gap we close, (b) independent corroboration of our realisation law, and (c) a repositioning that makes the paper *more* defensible, provided we cite the right papers and stop overclaiming.

---

## 0. The three findings that change the plan (again)

### 0.1 The effort–portability gap is now *named* by a 39-page review — and we answer it

**Marowka (2026)**, *"Productivity in HPC: A Critical Review from SLOC and Performance Portability to AI-Assisted Programming"* (arXiv:2610.07495) states plainly that recent productivity-in-performance-portability work (code divergence, convergence, semantic measures) has **"not established a convincing formal relationship between productivity and performance portability"**, and argues that SLOC misses hidden effort (learning, debugging, tuning, porting) while parallel constructs of "radically different conceptual complexity may occupy the same number of lines."

**Consequence for us:** this is now a *citable, third-party statement of our contribution*. Our abstract can read: *"Marowka (2026) notes that no convincing formal relationship between productivity and performance portability exists; we provide one, in the form of a rank reversal between a line-count proxy and a concept-based instrument."* That sentence is far stronger than our current phrasing, and it is defensible because it is exactly what we measured (F14/F18).

**Action:** cite Marowka 2026 in §I (introduction) and §IV (metrics), and add it to the "we do not claim" paragraph as the paper that *owns* the gap statement.

### 0.2 Our realisation law is now a general phenomenon — cite it as such

Three 2026 papers independently reproduce "work removed does not become time saved":

| Paper | Domain | Work removed | Time saved | Mechanism |
|---|---|---|---|---|
| **Pei et al. (2026)**, *"From Splats to Silicon"* (arXiv:2609.06157) | 3D Gaussian Splatting | 42% fewer associations | 4% forward time | reduction reaches radix sort but adds 0.47 GB of attribute-gathering/indexing traffic |
| **Tian (2026)**, *"When Do Fewer Visual Tokens Accelerate..."* (arXiv:2608.03649) | LLM vision | 8× more tokens removed | *less* time saved | post-vision pruning cannot avoid preprocessing/vision encoding |
| **Wen (2026)**, *"DrainSinkhorn"* (arXiv:2607.24741) | batched OT | R_work 1.19–4.70× | 1.10–1.60× | conversion requires B > S (waves/slots); otherwise work removal cannot save time |

**Consequence for us:** our claim is no longer "we found a graphics quirk." It is "we measured, on a bandwidth-bound kernel, the same conversion failure that Pei, Tian and Wen observe elsewhere, and we give the *two-input predictive form* (realised = 0.549·%peak + 1.364·work_removed − 0.944, R² = 0.917) that none of them provide." That reframing raises the paper's generality claim without overstating it.

**Action:** add Pei 2026 to §VI (discussion of realisation) and Tian 2026 to §IV (methodology, as a cross-domain break-even framework). Wen 2026 is optional but valuable as a theoretical backbone — see §4 item 7.

### 0.3 The field moved to primitives; our scope decision is now *more* defensible, not less

**ESVR (Jeon et al., IEEE VIS 2026)** (arXiv:2608.05564) and **Sharma & Schmalstieg (2025)** (arXiv:2509.11377) show primitive-based sparse rendering (ellipsoids, Gaussians) beating DVR on large data, and **Lossless-INR (Tang et al., IEEE VIS 2026)** (arXiv:2607.18150) shows bit-exact INR reconstruction. **No 2025–2026 paper claims to beat volumetric distance maps on regular-grid DVR** (librarian verified: distance maps remain "the currently fastest known technique" per Rauter 2024).

**Consequence for us:** our "we do not claim a novel ESS algorithm" paragraph (§3 of the spec) is now *stronger*, because the field has visibly moved on from grid ESS. The honest framing is: "we measure the portability behaviour of the classical grid representation, which the performance-portability literature still rests on, and which is the only representation for which a cross-model comparison is even meaningful." That is a scope decision, not a concession, and it matches what `main.tex` §2.4 already says — but it now needs the 2026 citations to back it.

**Action:** cite ESVR 2026 and Lossless-INR 2026 in `main.tex` §2.4 alongside Super-Gaussian, replacing the vague "where the field moved" sentence with a dated list.

---

## 1. The 15 new papers

Grouped by the role each would play. **Read order = number order within each group.**

### Theme F — Performance portability, 2025–2026 wave (the new baselines) (6)

| # | Paper | Venue / ID | What it establishes | Role for us |
|---|---|---|---|---|
| 21 | **Davis, Sivaraman, Kitson, Parasyris, Menon, Minn, Georgakoudis & Bhatele** — *Taking GPU Programming Models to Task for Performance Portability* | ICS'25 · arXiv:2402.08950 (v4, 2025) | 7 models (CUDA, HIP, Kokkos, RAJA, OpenMP, OpenACC, SYCL) × 5 proxy apps × NVIDIA (V100/A100/H100) + AMD (MI50/MI250X); SYCL fastest non-native in 11/25 pairs; OpenACC struggles on AMD | **The performance-only baseline we re-rank.** Cite as "the accepted ranking, without an effort axis" |
| 22 | **Hörold et al.** (18 authors, incl. Hoefler, Stevens) — *Performance Portability Explained: Insights from accelerating ICON microphysics* | arXiv:2611.14204 (2026) | 7 frameworks on an ICON climate kernel; introduces **"framework expressivity"**; Fortran rewrite cut Graupel to ~1/3 LoC; 3–4 person-months GT4Py support | **Our concept-count is the calibrated version of their expressivity.** Cite in §VII (discussion) |
| 23 | **Romeo, Shukla, Truzzi, Suriano & Mignone** — *On the Limits of Performance Portability in Directive-Based GPU Programming* | CF'26 Companion · arXiv:2606.12753 (2026) | gPLUTO OpenACC→OpenMP: ~3× app slowdown on MI250X, up to **47× kernel slowdown** from register spilling; explicitly calls for "refactoring complexity per kernel" | **The paper that asks for what we provide.** Cite in §I and §VII; quote the call |
| 24 | **HEP-CCE (Atif et al.)** — *Evaluating Application Characteristics for GPU Portability Layer Selection* | arXiv:2601.17526 (2026, ACAT'24) | Kokkos/Alpaka/SYCL/OpenMP/std::par on HEP testbeds; catalogues launch latency, compile time, atomics, RNG/FFT overhead | **Characteristic-driven selection** — cite in §VII as the "what to pick" literature our decision table complements |
| 25 | **Marowka** — *Productivity in HPC: A Critical Review from SLOC and Performance Portability to AI-Assisted Programming* | arXiv:2610.07495 (2026) | 39-page review; "no convincing formal relationship between productivity and performance portability"; AI-assisted porting shifts effort to verification | **The named gap. Cite first in related work, after Memeti** |
| 26 | **Ringlein, Parnell & Stoica (IBM)** — *GPU Performance Portability needs Autotuning* | arXiv:2505.03780 (2025) | Autotuned Triton matches SOTA with <2% of the LoC; 20× slowdown when reusing a config across GPUs | **Future-work hook** (autotuning closes the predicted gap) — already have Mametjanov 2013; this is the modern version |

### Theme G — Empty-space skipping and the primitive pivot (5)

| # | Paper | Venue / ID | What it establishes | Role for us |
|---|---|---|---|---|
| 27 | **Sharma & Schmalstieg** — *3D Gaussian Modeling and Ray Marching of OpenVDB datasets* | arXiv:2509.11377 (2025) | OpenVDB leaves → Gaussian primitives ray-marched in OptiX; up to 3 orders of magnitude fewer primitives; comparison vs NanoVDB HDDA | **The primitive pivot, VDB side.** Cite in §II (background) as where grid ESS is heading |
| 28 | **Jeon, Kim, Park, Lee & Jeong** — *ESVR: 3D Ellipsoid-based Sparse Volume Rendering* | IEEE VIS 2026 · arXiv:2608.05564 | Compact-support ellipsoids fitted to the raw intensity field; 43–223 FPS @ 800² on RTX 3090; up to 4 orders of magnitude compression; handles >10 GB volumes | **The primitive pivot, the new SOTA for large data.** Cite in §II and §IX (future work) |
| 29 | **Tang, Burke & Wang** — *Lossless-INR: Lossless Volumetric Implicit Neural Representations* | IEEE VIS 2026 short · arXiv:2607.18150 | Bit-plane decomposition → bit-exact reconstruction; octree block partitioning for adaptive subdivision | **Cite in §II** as the neural-representation frontier (extends Sahistan 2026) |
| 30 | **Blanc, Deschaud & Paljic** — *RayGaussX* | arXiv:2509.07782 (2025) | Adds empty-space skipping + adaptive sampling to RayGauss (elliptical basis functions + BVH); 5–12× faster training, 50–80× rendering FPS | **Cite in §II** as ESS applied to a non-grid representation |
| 31 | **Fukuda et al.** — *CTBakeGS* | arXiv:2610.37406 (2026) | Training-free baking of a CT volume rendering into 3DGS on an adaptive octree of mm cells; 68 FPS @ 800² on a laptop | **Cite in §II** as the "single-TF bake" trade-off we avoid |

### Theme H — Work removed ≠ time saved (corroboration of our realisation law) (5)

| # | Paper | Venue / ID | What it establishes | Role for us |
|---|---|---|---|---|
| 32 | **Hepkema, Wu, Kozyrakis, Chronis, Alonso** — *Over the Memory Wall, Into the Instruction Wall* | arXiv:2608.13696 (2026) | TPC-H on L4 vs GH200: 13.4× bandwidth → 5.2× speedup; 70.1% of compute-bound time uses <75% of peak IPC; introduces a 75%-of-peak classification | **Empirical anchor for our %peak axis.** Cite in §IV (metrics) and §VI |
| 33 | **Pei et al.** — *From Splats to Silicon: Rethinking Computational Efficiency of 3DGS* | arXiv:2609.06157 (2026) | 42% fewer associations → 4% forward-time reduction; DRAM traffic *rises* 19%; "reduction must reach the backend" | **The closest cross-domain parallel. Cite in §VI** as independent corroboration |
| 34 | **Joseph, Aragón, Parcerisa & González** — *WaSP: Warp Scheduling to Mimic Prefetching in Graphics Workloads* | arXiv:2404.06156 (2024) | Tile-based-renderer warp scheduler: 9% memory-latency reduction from MLP overlap, *without* changing miss counts | **The texture/MLP half of our story.** Cite in §VI (why texture-bound kernels are latency-limited) |
| 35 | **Tian** — *When Do Fewer Visual Tokens Accelerate Multimodal Inference?* | arXiv:2608.03649 (2026) | Break-even framework: decomposes latency into shared/decision/execution work; 8× more tokens removed → less time saved | **Methodology parallel.** Cite in §IV (break-even framing) |
| 36 | **Wen** — *DrainSinkhorn: Instance-Resident Batched Entropic Optimal Transport on GPUs* | arXiv:2607.24741 (2026) | Proposition 1: analytical bound on when work removal saves time, as a function of waves/slots (S) and fixed overhead σ | **Theoretical backbone (optional).** See §4 item 7 |

### Reserve list (cite only if discussed)

- **Xu et al.** — *Efficient Multi-Material Volume Rendering for Realistic Visualization with Complex Transfer Functions*, *J. Imaging* 2025. Multi-hierarchical volumetric acceleration structure with multi-level search/traversal for complex TFs; compares against macro-cell and Residency Octree. Cite if we add a "complex TF" discussion.
- **Derin & Harada** — *Fast First-Hit Determination for Large and Composite Sparse Volumetric Data Structures with Mesh Shaders*, SIGGRAPH Asia 2025 Poster. Adds an acceleration structure over VDB Level-1 nodes to jump HDDA between nodes. Cite if we discuss VDB traversal.
- **Leinhauser et al.** — *Metrics and Design of an Instruction Roofline Model for AMD GPUs* (arXiv:2110.08221) — already in reserve; now more relevant given Hepkema 2026.

---

## 2. Gap matrix — everything the literature leaves open

Ranked by how directly each gap is closable by RayPort's *existing* or *planned* work. **Bold** = closable within the current 16-week plan without new experiments beyond what is already scheduled.

| # | Gap | Who states it | RayPort status | Closable? |
|---|---|---|---|---|
| G1 | **No formal relationship between productivity and performance portability** | Marowka 2026 (named); implicit in all prior | F14/F18 rank reversal; model missing | **Yes — needs write-up, not new data** |
| G2 | **Performance-only rankings with no effort axis** | Davis 2025; Hörold 2026 (expressivity, qualitative) | 3 of 6 backends scored | Partially — needs OpenACC/MPI/Numba rungs |
| G3 | **Abstraction cost attributed only qualitatively** ("compiler maturity") | Romeo 2026 (47× from register spilling, no effort metric) | Not measured (no OpenACC rung yet) | Needs OpenACC rung + effort score |
| G4 | **Characteristic-driven model selection without effort** | HEP-CCE 2026 | Decision table exists (discussion §VII) | **Yes — write-up** |
| G5 | **Work removed ≠ time saved, with no predictive form** | Pei 2026, Tian 2026, Wen 2026 (bound) | F16/F20 two-axis model (R² 0.917) | **Yes — already have it; needs cross-domain citation** |
| G6 | **Texture-bound / MLP-bound kernels under-utilise bandwidth** | Joseph 2024 (WaSP); Hepkema 2026 (75% threshold) | F9/F10/F11 (40% of peak, MLP) | **Yes — write-up + cite Hepkema threshold** |
| G7 | **Hardware-capacity increase ≠ proportional speedup** | Hepkema 2026 (13.4× → 5.2×) | Not tested (single device) | Needs T4/P100 (already planned, COLAB.md) |
| G8 | **Which ESS technique survives porting?** | Rauter 2024 (distance maps fastest); no portability study | Brick only; octree + distance maps promised | Needs implementation (student tasks) |
| G9 | **Classical grid DVR as the portable representation** | implicit (field moved to primitives) | Stated in main.tex §2.4 | **Yes — add 2026 citations** |
| G10 | **Reproducibility / artifact evaluation** | Davis 2025 (Spack); Marowka 2026 (AI-assisted porting) | Manifest + bench.py; no DOI, no pinned env | Needs Zenodo DOI (2 days) |
| G11 | **Interaction between the two realisation axes** | F19/F20 (not significant, p≈0.11, low power) | n=2 per cell | Optional: more reps on cool machine |
| G12 | **Occupancy raising before cross-backend comparison** | F9 (40% of peak baseline) | Block-size sweep E4 not run | Needs E4 run (planned, week 4) |

**Gaps that are NOT closable by us and should be stated as such:** G7 (needs cloud devices — planned), G3 (needs OpenACC rung — planned but gated), G8 (needs distance-map implementation — planned). Everything else is write-up or citation work.

---

## 3. What we are solving — the mapping

Our four contributions, restated with the 2026 citations attached, and which gap each closes:

### Contribution 1 — Bit-identical multi-model DVR kernel
- **Closes:** G9 (classical grid DVR as the portable representation), partially G2.
- **Status:** 3 of 5 rungs (cpu, cuda, simd). OpenACC/MPI/Numba remain. The 2026 wave makes this *more* valuable: Davis 2025 shows 7 models compared on performance only; nobody has done it with an effort axis or on a graphics kernel.
- **2026 citation to add:** Davis 2025 as "the performance-only comparison we extend."

### Contribution 2 — Effort-vs-efficiency characterisation (composite instrument)
- **Closes:** G1 (named gap), G2, G3, G4.
- **Status:** instrument complete (LOC, 20-item concept list, hours); scored for 3 backends. The rank reversal (F18) is the headline evidence.
- **2026 citation to add:** Marowka 2026 (the named gap), Hörold 2026 (expressivity → our concept count), Romeo 2026 (the call for refactoring complexity).

### Contribution 3 — Validated predictive model of achievable efficiency
- **Closes:** G5 (predictive form), G6 (MLP/texture story), G7 (pending cloud devices).
- **Status:** two-axis model R² = 0.917 on 16 configs, factorial decomposition 72.7/19.6/3.9/3.8, interaction not significant (p≈0.11). Cross-device validation pending.
- **2026 citation to add:** Hepkema 2026 (75%-of-peak classification as the threshold we adopt), Pei 2026 (cross-domain corroboration), Joseph 2024 (WaSP, MLP in texture-bound kernels).

### Contribution 4 — ESS-portability finding (which skipping survives porting)
- **Closes:** G8.
- **Status:** brick grid only; octree + distance maps are student tasks. The 2026 wave confirms distance maps are still SOTA (no paper beats them) and that the field has pivoted to primitives — which *strengthens* the "classical grid is the portable choice" framing.

### "We do not claim" paragraph — updated for 2026
Add to the existing paragraph:
- We do not claim a novel primitive representation; ESVR (Jeon et al., VIS 2026) and OpenVDB-Gaussian (Sharma & Schmalstieg 2025) own the move from grids to primitives, and we deliberately stay on the grid.
- We do not claim the first *cross-domain* observation of the work-removed≠time-saved gap; Pei et al. (2026), Tian (2026) and Wen (2026) observe it in 3DGS, LLM inference and batched OT respectively. We provide the *predictive two-input form* and the *graphics-kernel instance*.

---

## 4. Improvement roadmap — toward perfection

Prioritised by (impact on the paper's defensibility) ÷ (effort). Items 1–4 are **write-up or citation work** that can be done in a day and close real gaps. Items 5–8 are **code/experiment work** already in the 16-week plan.

### Tier 1 — do this week (write-up, no new data)

1. **Rewrite the abstract's opening** to cite Marowka 2026 as the named gap. (closes G1) — 1 hour.
2. **Add the 2026 citation block to `main.tex` §2.4** (Super-Gaussian + ESVR + Lossless-INR + Sharma) and §I (Davis, Hörold, Romeo, Marowka). (closes G9) — 2 hours.
3. **Add Hepkema 2026's 75%-of-peak threshold** to §IV (metrics) as the classification we adopt for "cross-backend comparisons only above 70% of peak." (closes G6) — 30 min.
4. **Add Pei 2026 as cross-domain corroboration** in §VI (realisation) with the 42%→4% number. (closes G5) — 30 min.
5. **Add the "we do not claim" additions** (primitive representation; cross-domain gap observation) to `main.tex` §1 and `Project_Spec` §2. (closes G9) — 30 min.

### Tier 2 — this month (small experiments already planned)

6. **Run E4 (block-size sweep 64/128/256/512)** and report occupancy raising. This is the single most important experimental gap: our GPU baseline sits at ~40% of peak, and a reviewer will (correctly) say the cross-backend comparison is unfair until it is above ~70%. (closes G12, G7-partially) — 1 day.
7. **Re-run E10 on a cool machine** with `--cooldown 10` and close the browser GPU client, to get n=2 per cell cleanly (already have it, but verify no throttled rows). Actually already done (F20). Instead: **gather n=3 or n=4 per cell** if thermal budget allows, to push the interaction test's power up. (closes G11) — 1 day, conditional on thermals.
8. **Score effort for the SIMD backend fully** (already done, F18) and write the concept-list justification in `spec/effort_metric.md`. (closes G2-partially) — 0.5 day.

### Tier 3 — the 16-week plan items that decide the paper

9. **Implement OpenACC rung** (gate G3, week 7). This is the single highest-leverage item: without it, contribution #1 is "three models" and contribution #2 is "three backends," and the paper's effort rank-reversal has n=3 instead of n=6. Romeo 2026's call for "refactoring complexity per kernel" is the citation that makes this worth doing. (closes G2, G3) — 2–3 weeks.
10. **Implement MPI rung** (week 6). Single-node 1/2/4/8 ranks, image-space decomposition. (closes G2) — 1 week.
11. **Implement Numba rung** (week 8). `@cuda.jit`, plus the compile+runtime overhead measurement (PAGP-V requirement). Morgan 2024/2025 legitimises this. (closes G2) — 1 week.
12. **Implement octree ESS + distance-map ESS** as the second axis (spec §4, "cheap — one inner loop"). Given the field pivoted to primitives, this is now *more* defensible as "the portability behaviour of classical grid acceleration," not less. (closes G8) — 1–2 weeks.
13. **Run on Colab T4 + Kaggle P100** (G2 gate, week 5). Cross-device validation of the realisation law. Hepkema 2026's 75%-threshold framing is the natural way to report it. (closes G7) — 1 week.

### Tier 4 — perfection (do last, only if time permits)

14. **Add a theoretical section** citing Wen 2026 (DrainSinkhorn, Proposition 1) as the analytical bound on when work removal saves time, and showing our empirical law is the graphics-kernel instance. This is the difference between "we fitted a line" and "we connected an empirical law to a known bound." (closes G5-deeply) — 2 days, only after Tiers 1–3.
15. **Release the artifact** with a Zenodo DOI, pinned versions, raw logs. (closes G10) — 2 days.
16. **Add a practitioner decision table** (already in discussion) extended with the 2026 models' data. — 1 day.

### What NOT to do (scope discipline)

- **Do not** implement a primitive-based renderer (ESVR/3DGS). That is a different paper, and it would make RayPort's contribution vanish into a crowded space. The 2026 wave's pivot to primitives is a *positioning* opportunity, not a *scope* one.
- **Do not** chase a new ESS algorithm. Distance maps are still SOTA; we measure portability, not invent acceleration.
- **Do not** add a motion-to-photon VR latency claim (already scoped out in spec §11).
- **Do not** submit a graphics-venue cut and a performance-venue cut from the same data (spec §7, salami-slicing warning). One comprehensive paper.

---

## 5. Citation integration plan — where each new paper goes

| Paper | Section | Sentence it supports |
|---|---|---|
| Marowka 2026 (2610.07495) | §I (first sentence of related work), §IV | "Marowka (2026) notes that no convincing formal relationship between productivity and performance portability exists" |
| Davis 2025 (2402.08950) | §I, §III (models) | "Davis et al. (2025) compare seven models on performance only; we add the effort axis" |
| Hörold 2026 (2611.14204) | §VII (discussion) | "expressivity (Hörold et al. 2026) is the qualitative precursor to our concept count" |
| Romeo 2026 (2606.12753) | §I, §VII | quote: "quantifying porting effort alongside performance gain ... would further make these findings more actionable" |
| HEP-CCE 2026 (2601.17526) | §VII | characteristic-driven selection literature |
| Ringlein 2025 (2505.03780) | §IX (future work) | autotuning closes the predicted gap |
| Sharma 2025 (2509.11377) | §II | OpenVDB → Gaussian primitive pivot |
| ESVR 2026 (2608.05564) | §II, §IX | primitive-based SOTA for large data |
| Lossless-INR 2026 (2607.18150) | §II | bit-exact INR (extends Sahistan 2026) |
| Blanc 2025 (2509.07782) | §II | ESS applied to non-grid representation |
| Fukuda 2026 (2610.37406) | §II | single-TF bake trade-off |
| Hepkema 2026 (2608.13696) | §IV, §VI | 75%-of-peak classification; 13.4× → 5.2× |
| Pei 2026 (2609.06157) | §VI | 42% → 4% cross-domain corroboration |
| Joseph 2024 (2404.06156) | §VI | MLP in texture-bound kernels |
| Tian 2026 (2608.03649) | §IV | break-even methodology |
| Wen 2026 (2607.24741) | §IV or §VI (optional) | analytical bound (Proposition 1) |

**Coverage rule (carried over from the 20-paper survey):** every cited paper must be *discussed*, not just listed. Padding is obvious to a reviewer. The 15 above are all defensible citations; the reserve list should only be cited if a specific sentence needs them.

---

## 6. The honest odds, updated

The 2026 wave does not change the odds materially, but it does two useful things:

- **It gives us a named, citable gap statement** (Marowka 2026), which makes the introduction's "what is open" sentence checkable in one line.
- **It gives us independent corroboration** (Pei/Tian/Wen) of our realisation law, which makes the discussion's "this generalises" claim defensible rather than aspirational.

What it does **not** do is reduce the work: the paper's defensibility still rests on (a) running the remaining three rungs, (b) raising the GPU baseline above ~70% of peak, and (c) cross-device validation. Those are unchanged. The honest odds stay at **completion ~85%, submission ~75%, Q1 acceptance ~35–45% first submission** — but the *quality* of the submitted artifact is now higher for the same effort, because the citations and framing are sharper.

---

---

## 7. Second research pass (Nov 2026) — octree on GPU, OpenACC/Numba on modern hardware

A focused follow-up on the two remaining implementation gaps: octree-based ESS (the
last unimplemented ESS mode) and the OpenACC/Numba rungs.

### 7.1 Octree empty-space skipping on GPU — the field has moved on

A targeted arXiv search (octree + volume rendering + GPU, 2024–2026) found **no new
paper that implements octree-based empty-space skipping for scalar DVR**. The recent
momentum is elsewhere:

- **Zellmann, Jaros, Amstutz & Wald (2025)**, *"GPU Volume Rendering with Hierarchical
  Compression Using VDB"* (arXiv:2504.04564) — VDB tree + uniform macrocell grid with
  3D-DDA; **explicitly argues that hierarchical (octree-style) space skipping shows
  diminishing returns with RGBA transfer functions**. This is a direct counterpoint to
  our contribution #4 and must be cited and answered: our answer is that we do not
  claim octree is faster, we measure which acceleration survives porting, and the
  diminishing-returns claim is itself an operating-point statement (consistent with F12).
- **OREN-X (Dai et al., 2026)** (arXiv:2609.29157) — GPU ray-octree traversal in
  production (robotics SDF/radiance rendering), evidence that GPU octree traversal is
  viable.
- **Volcanite (Dolp et al., 2026)** (arXiv:2609.36898) — DDA octree traversal on GPU
  for segmentation volumes (100 fps, 0.5 trillion voxels).
- **Palace (Drees et al., 2025)** (arXiv:2509.26213) — empty-space skipping via a
  const chunk table (not octree), a useful non-octree baseline.

**Consequence for us:** the literature does not provide an octree-vs-distance-map
comparison for scalar DVR, which is exactly our gap. But it does provide a ready-made
objection (Zellmann 2025's diminishing-returns claim) that we must pre-empt. Cite
Zellmann 2025 in §II and §IX.

### 7.2 Numba and OpenACC on modern NVIDIA (2025–2026)

- **Liberati et al. (2026)**, *"GPU Acceleration of Learning With Errors KEMs Using
  OpenACC for Post-Quantum Cryptography"* (arXiv:2606.01211) — OpenACC on Volta/Ampere/
  Hopper/GH200; "the maturity of the NVIDIA compiler software stack now enables high
  performance, in some cases approaching or even exceeding CUDA." The strongest recent
  endorsement of OpenACC as a viable rung. Cite in §III (models) and §VII.
- **Yin et al. (2025)**, *"GPU acceleration of non-equilibrium Green's function
  calculation using OpenACC and CUDA FORTRAN"* (arXiv:2505.19467) — already in the
  survey; confirms the OpenACC-vs-CUDA control trade-off and gives the loop-fusion/single-
  launch best practices for the OpenACC rung.
- **Morgan et al. (2025)**, *"Enabling GPU Portability into the Numba-JITed MC/DC"*
  (arXiv:2501.05440) — Numba `@cuda.jit` on V100/MI250X/MI300A from one Python source;
  5–15× over 112 CPU cores on NVIDIA, 0.7× on MI250X. Validates Numba as a real middle
  rung and warns about the Numba-CUDA packaging transition.
- **Davis et al. (2025)**, *"Taking GPU Programming Models to Task"* (arXiv:2402.08950,
  ICS'25) — OpenACC "struggles" on AMD (Clacc) but is consistent on NVIDIA. Sets
  realistic expectations: position OpenACC as an NVIDIA-targeted incremental-portability
  rung, not a peak-performance one.

**Consequence for us:** the OpenACC rung is more defensible than the spec feared (gate G3).
The NVIDIA compiler stack has matured to the point where OpenACC can approach CUDA on
Ampere/Hopper with proper optimization (fusion, single launch, data residency). The Numba
rung is validated by MC/DC. Both rungs should target NVIDIA only and document the AMD
caveat.

---

*End of addendum (second pass). All papers retrieved live from arXiv in Nov 2026.*
*End of addendum. All papers were retrieved live from arXiv in Nov 2026. Verify volume/page numbers against publisher records before submission, per the convention in `docs/paper/refs.bib`.*
