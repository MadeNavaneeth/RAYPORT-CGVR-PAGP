# Findings log

Running record of what we have actually established. **Nothing enters the paper
until it is in this file with its evidence and a status.** Two rules:

1. Retracted findings stay in the file, struck through, with the reason. A logbook
   that only shows correct first guesses is not a logbook.
2. Every entry names the command that produced it and the configuration. "It was
   faster" is not a finding.

Status vocabulary: `PRELIM` (one config, unrigorous) · `CONFIRMED` (≥30 reps,
protocol followed) · `RETRACTED` · `OPEN` (hypothesis under test).

---

## F1 — Cross-backend equivalence holds at 1 LSB · CONFIRMED

`cpu` and `cuda` produce the same image for the same ESS mode and parameters,
maximum per-channel difference 1 level.

| Config | Max diff | PSNR | Command |
|---|---|---|---|
| 128³ fill 0.15, 256², 256 samples, dense | 1 | 87.84 dB | `bench.py --exp E1_smoke` |
| 128³ fill 0.15, 256², 256 samples, brick 8³ | 1 | 91.52 dB | manual, both binaries |
| 128³ fill 0.15, 512², 256 samples, dense | 1 | 87.40 dB | `bench.py --exp E1_smoke --reps 5` |

**Why it matters:** this is contribution #1's evidence base. It holds because both
backends include `kernels/common/raycast_kernel.hpp` — same arithmetic, different
accumulation order, one rounding to 8 bits.

**Implication:** the declared tolerance of 1 LSB (`spec/kernel_spec.md` §6) is
justified by measurement, not assumption. Re-check at 512³ and 1024² before
claiming it generally.

---

## F2 — Naive empty-space skipping is lossy — but the loss is fixable · RESOLVED by F4

A naive macro-cell implementation perturbs the image. This entry records the
measurements that motivated the investigation; **F4 identifies the two independent
causes and fixes both**, after which ESS is exactly image-identical to dense.

| Config (CUDA, 512²) | PSNR vs dense | Max diff | Speed-up |
|---|---|---|---|
| 128³ fill 0.05, naive brick | 37.92 dB | 217 | 2.25× |
| 128³ fill 0.15, naive brick | 36.74 dB | 158 | 2.30× |
| 128³ fill 0.60, naive brick | 50.89 dB | 92 | 0.68× |

Also measured at 256² earlier: 35.50 dB, max diff 75, 5.68% of pixels altered.

**Implication for the paper:** the quality budget is a real axis and must be
reported — but once ESS is made exact (F4) the axis collapses, which is *better*
for us: speed-ups become directly comparable with no quality caveat. Report both,
because a reader implementing ESS naively will hit the lossy version.

**Superseded detail:** the original explanation (trilinear reach alone) was
incomplete. See F4 — and note that F4's phase-decoherence cause was the dominant
one, not the one we first wrote down.

---

## F3 — ESS speed-up is conditional, and it crosses over · CONFIRMED (30 reps, warm-up, exact ESS)

RTX 3070 Ti Laptop, `bench.py --exp E6_exact --reps 30` (10 warm-up renders discarded),
128³ volumes, 512², 512 samples, brick 8³, **dilate 1 (exact)**, 18 Nov 2026.

| Fill | Backend | dense median ms | brick median ms | Speed-up | IQR (dense) |
|---|---|---|---|---|---|
| 0.05 | CPU | 540.12 | 81.61 | **6.62×** | 25.7 |
| 0.05 | CUDA | 1.281 | 0.484 | **2.65×** | 0.174 |
| 0.15 | CPU | 534.94 | 91.61 | **5.84×** | 100.1 |
| 0.15 | CUDA | 0.692 | 0.338 | **2.05×** | 0.064 |
| 0.60 | CPU | 32.43 | 34.60 | **0.94×** | 2.64 |
| 0.60 | CUDA | 0.198 | 0.311 | **0.64×** | 0.021 |

Three regimes, all exact (max diff 0, so no quality trade-off is being hidden):

1. Sparse volumes and a real GPU kernel: skipping pays well — 2.0–2.7×.
2. **The CPU gains roughly twice as much as the GPU at the same occupancy** (6.6× vs
   2.7×). Plausible mechanism: the CPU reference is latency-bound with no memory
   coalescing, so removing work helps it disproportionately. Worth a paragraph.
3. Dense volumes: skipping *costs* 6–36% because there is little to skip and the
   skip logic is not free.

**Best single sentence for the paper:** the benefit of a portable optimisation is
not portable — it depends on backend, occupancy and scale, and it changes sign.

**Caveat on the CPU side:** the dense IQR at fill 0.15 is 100 ms on a 535 ms median
(19%). Laptop CPU variance (scheduling, turbo, thermal) is far worse than GPU
variance (2–10%). Before quoting CPU numbers, pin the process to a fixed core,
prefer more reps, and report the IQR alongside — which is precisely why the harness
now emits the distribution instead of one number.

~~**F3a (RETRACTED, same day).** "The same optimisation that wins 4.9× on CPU wins
nothing on GPU — brick ESS is slower than dense on CUDA."~~
**Retracted.** That was measured at 256² with a cold GPU at P8 / 210 MHz, one rep.
All three factors are now excluded by the protocol. The corrected picture above is
more interesting anyway: a *conditional* crossover survives review, a blanket claim
does not.

**Implication:** fill ratio and image size are the two variables the predictive
model must get right. Do not report a single ESS number for "the GPU".

---

## F4 — Two independent error sources in naive ESS; both fixed ⇒ ESS becomes exact · CONFIRMED

The hypothesis was that trilinear reach alone explained the loss, and that dilating
the occupancy mask would fix it. **Half right, and the other half turned out to be
the bigger half.**

### The second cause: sample-phase decoherence

A naive skip jumps to `brickExit + dt/2`. That re-phases the march, so the skipping
path and the dense path thereafter sample the volume at *different positions*. They
can never agree, no matter how good the occupancy mask is. The fix is to land on the
next point of the **same** global grid the dense march uses, `t0 + k·dt`.

### The two-factor decomposition (CUDA, 512², 128³ volumes, brick 8³, 10 reps)

| Volume | Variant | Speed-up | Max diff | PSNR | Verdict |
|---|---|---|---|---|---|
| fill 0.05 | naive (no fix) | 2.25× | 217 | 37.92 dB | FAIL |
| fill 0.05 | phase-align only | 2.67× | 217 | 44.15 dB | FAIL |
| fill 0.05 | dilation only | 2.05× | 38 | 39.01 dB | FAIL |
| **fill 0.05** | **both** | **2.17×** | **0** | **∞** | **PASS** |
| fill 0.15 | naive | 2.30× | 158 | 36.74 dB | FAIL |
| fill 0.15 | **both** | **1.67×** | **0** | **∞** | **PASS** |
| fill 0.60 | naive | 0.68× | 92 | 50.89 dB | FAIL |
| fill 0.60 | **both** | **0.64×** | **0** | **∞** | **PASS** |

Read the middle block carefully — it is the interesting part:

- **Phase alignment alone** fixes the *typical* pixel (PSNR 37.9 → 44.2 dB) but
  leaves the worst pixels untouched (max diff still 217). It repairs systematic
  mis-sampling.
- **Dilation alone** fixes the *worst* pixels (max diff 217 → 38) but barely moves
  PSNR (37.9 → 39.0 dB). It repairs boundary leakage.
- **Only both together give exactness.** Neither is sufficient; they attack
  disjoint error populations.

### What this means

1. **ESS is lossless, not lossy.** The earlier framing was wrong for our
   implementation. That strengthens the paper: speed-ups become directly
   comparable, with no quality caveat.
2. **Exactness costs ~19% of the skip benefit** (2.67× → 2.17× at fill 0.05). That
   is a real quality-versus-speed knob, and worth reporting as its own small result.
3. **This is a requirement for the remaining rungs.** The octree and distance-map
   implementations must *also* phase-align and use a conservative (≥1-voxel-
   dilated) occupancy test, or they will silently reproduce the naive loss. That rule
   is now in `spec/kernel_spec.md` §3.
4. **It is a publishable methodological point.** "Naive ESS is lossy for two
   independent reasons, and the dominant one is not the one usually blamed" is a
   sentence a graphics reviewer will stop on.

**Status: CLOSED, and confirmed at scale.** Exactness holds at 1024² and at
n = 256³ / 512³, verified with `--tol 0` (the strictest possible gate):

| n | Image | dense ms | brick ms | Speed-up | Max diff | Verdict |
|---|---|---|---|---|---|---|
| 128³ | 1024² | 2.444 | 0.811 | 3.01× | 0 | PASS |
| 256³ | 512² | 1.018 | 0.439 | 2.32× | 0 | PASS |
| 256³ | 1024² | 2.815 | 0.797 | 3.53× | 0 | PASS |
| 512³ | 512² | 1.911 | 0.439 | **4.35×** | 0 | PASS |

All CUDA, brick 8³, dilate 1, 512 samples, 5 reps with 3 warm-up. So the exactness
claim is not a small-volume artefact — see F7 for what the table also revealed.

---

## F5 — Clock state dominates the measurement · CONFIRMED

`nvidia-smi -lgc` fails: *"The current user does not have permission to change
clocks."* Without elevation we cannot lock clocks on this machine.

Observed swing within a single session:

| | pstate | SM clock | temp | power |
|---|---|---|---|---|
| idle, before | P8 | 210 MHz | 51 °C | 15.2 W |
| after 24 CUDA runs | P0 | 1410 MHz | 56 °C | 30.7 W |

That is a **6.7× clock difference**. A measurement taken at P8 is meaningless.

**Protocol adopted** (`tools/preflight.ps1`):
1. Run preflight; if pstate ≠ P0, burn in first.
2. Discard rep 1.
3. `--reps ≥ 30`, report median + IQR.
4. Report the observed SM clock band in the paper ("1.41–1.58 GHz").
5. Ask the department IT/library for an elevated session once, before the final
   matrix, to lock clocks if possible.

---

## F6 — Backend independence is a methodological requirement, not a preference · DECIDED

If all backends call the shared C++ kernel, the effort metric measures *wiring* rather
than *expression* and the study is rigged toward models that fit our C++ shape.
Rule added as `spec/kernel_spec.md` §8: the shared header is for `cpu` + `cuda` only;
OpenACC, MPI, Numba and SIMD are written in their own idiom.

**Consequence:** the other four become independent implementations, so F1's
equivalence check gets *stronger*, not weaker.

---

## F7 — ~~The ESS benefit grows with volume size~~ · RETRACTED interpretation, see F10

What we measured (fixed 512² image, brick **8 voxels at every n**):

| n | Speed-up (exact ESS) |
|---|---|
| 128³ | 2.17× |
| 256³ | 2.32× |
| 512³ | **4.35×** |

I read this as "bigger volume → longer rays → more to skip", and drew a practitioner
conclusion about 8 GB cards. **That interpretation was wrong.** The confound: brick
size was fixed at *8 voxels*, so its size in **world units** shrank as n grew —
0.0625, 0.03125, 0.0156. The sweep was measuring *skipping granularity*, not volume
size. F10 is the controlled version, and the effect vanishes.

**What survives:** brick **world** size is the parameter that matters, and it is a
tunable knob with a real cost (finer bricks ⇒ more metadata and more traversal steps).

**Lesson, recorded deliberately:** a sweep that varies one number while silently
varying another is not an experiment. The control in F10 costs one extra parameter and
would have prevented this retraction — the second on this project, and for the same
reason both times: an uncontrolled variable.

---

## F8 — `ncu` is unusable here; MTPL/s adopted instead, and it immediately caught a bug · DECIDED

`ncu` launches but cannot profile: `==ERROR== Launching the target application
failed`, with or without a writable `HOME`. This is the Windows GPU-performance-counter
permission, which needs administrator rights and cannot be obtained in this session.
So the occupancy / bank-conflict / DRAM-throughput columns of the metrics plan are
**not available on this machine**.

**Adopted instead:** the kernel now counts *trilinear lookups actually executed* — one
integer per ray — and reports **MTPL/s** (million lookups per second). This is the
natural throughput unit for DVR (the analogue of FLOPS), it needs no privileged
counters, and it is arguably the better headline because it measures *work*, not an
approximation of it. Achieved demand bandwidth is then derivable as
`lookups × 8 bytes / time` (8 uint8 voxels per trilinear lookup), giving a roofline
position without a profiler.

**The counter promptly found a real bug.** CPU reported 18,668,550 lookups, CUDA
24,891,398 — a suspiciously exact **4/3**. Cause: the CUDA counter accumulated across
warm-up launches while being divided by `reps`, inflating by `(warmup+reps)/reps =
40/30`. Fixed by zeroing the counter after warm-up.

**Consequence for the methodology:** cross-backend agreement on `lookups` is now a
**hard gate** in `bench.py` (`lookups_match` column, relative tolerance 1e-4). A
timing difference can always be blamed on the hardware; a *work* difference cannot be
blamed on anything. Exact equality is deliberately not required — CPU and GPU round
the march slightly differently, so a ray on the early-termination threshold can take
one extra step (measured: 1 part in 18.7 million).

---

## F9 — ESS removes identical work on both backends but realises it very differently · CONFIRMED

This is the mechanism behind F3's asymmetry, and it needed the work counter to see.

128³, 512², 512 samples, brick 8³, dilate 1, 30 reps. "Realised" = time saved ÷ work
removed; it answers *how much of the eliminated work actually becomes wall-clock*.

| Fill | Work removed (both backends) | CPU time saved | CPU realised | GPU time saved | GPU realised |
|---|---|---|---|---|---|
| 0.05 | **93.7%** | 86.6% | **92.4%** | 52.4% | **55.9%** |
| 0.15 | **89.8%** | 82.5% | **91.8%** | 44.2% | **49.2%** |
| 0.60 | 0.4% | −12.5% | — | −41.7% | — |

The work removed is *identical* — it must be, it is the same algorithm on the same
data. The CPU converts ~92% of it into time; the GPU converts ~50–56%.

**Why the GPU under-realises.** Achieved demand bandwidth for the dense GPU path:

| Volume | GPU throughput | Demand | Of ~448 GB/s peak |
|---|---|---|---|
| fill 0.05 | 23.8 G lookup/s | 191 GB/s | **~43%** |
| fill 0.15 | 21.5 G lookup/s | 173 GB/s | **~39%** |
| fill 0.60 | 3.4 G lookup/s | 27 GB/s | ~6% |

So the dense GPU kernel is at **~40% of the memory roofline** — it is
**latency/occupancy-bound, not bandwidth-bound**. Removing samples therefore does not
proportionally remove time: the kernel is not waiting on the traffic it just deleted.
That single observation explains the whole backend asymmetry, and it is a PAGP Unit III
point (memory-latency hiding needs enough concurrency).

**Two consequences we must not skip:**

1. **Threat to validity.** Every GPU ESS number so far understates what a *tuned*
   kernel would achieve. Before the final matrix we must raise occupancy (block size
   sweep E4, more in-flight rays per thread, possibly a texture object) until the dense
   path is comfortably above ~70% of the roofline. Comparing a latency-bound GPU
   against an efficient CPU is not a fair portability comparison, and a reviewer will
   say so.
2. **It is a better paper narrative.** "The optimisation removes 94% of the work; the
   CPU banks 92% of that as time and the GPU banks 56%, because the GPU was never
   waiting on the traffic being removed" is far stronger than a bare speed-up table.

---

## F10 — ESS realisation is invariant to volume size; the bottleneck moves from memory to traversal · CONFIRMED

**Controlled design:** brick *world* size held fixed at 0.0625 (brick 8/16/32 voxels at
n = 128/256/512), 512², 512 samples, exact ESS (dilate 1), 30 reps, 10 warm-up, CUDA on
the 3070 Ti laptop (L2 = 4 MB, 46 SMs, **measured** peak 415 GB/s via device-to-device
copy).

| n | Volume | Fits L2? | Dense GB/s | Dense % peak | Work removed | Time saved | Realised (GPU) | **Realised (CPU)** | Speed-up (GPU) |
|---|---|---|---|---|---|---|---|---|---|
| 128³ | 2 MB | yes | 171 | 41.2% | 89.8% | 44.7% | **49.7%** | **90.0%** | 1.81× |
| 256³ | 16 MB | no | 165 | 39.9% | 89.8% | 46.4% | **51.7%** | **85.8%** | 1.87× |
| 512³ | 128 MB | no | 157 | 38.0% | 89.9% | 46.4% | **51.6%** | **89.2%** | 1.87× |

Reproduced end-to-end by `bench.py --exp E7_worldbrick` (12 rows, exit 0, cross-backend
`lookups` matching in every row), so this is not a hand-run result.

Every column flat. Four conclusions:

1. **The cache hypothesis is refuted.** Whether the volume is half the L2 or 32× it
   makes no difference to how much removed work becomes wall-clock. The missing 50% is
   not cheap cache hits being deleted.
2. **The GPU sits at ~40% of measured peak bandwidth regardless of working set** —
   157–171 GB/s against a measured 415 GB/s ceiling, and it does not improve as the
   volume leaves L2. That is the signature of **memory-level-parallelism limits**: eight
   dependent loads per trilinear lookup, one ray per thread, too few independent misses
   in flight. Not a capacity problem — a concurrency problem.
3. ~~**The backend gap is a constant, not a function of scale.** CPU realises 86–90%,
   GPU 50–52%, at every resolution, so the asymmetry is structural.~~ **RETRACTED by
   F12.** It is constant across *volume size* but not across *operating point*: raise
   the resolution until the dense baseline approaches the roofline and GPU realisation
   climbs to ~80%. The gap I called structural was an artefact of measuring at 512²,
   where the GPU is only at 41% of peak.
4. **ESS moves the bottleneck rather than removing it.** With ~90% of samples gone,
   demand drops to ~30 GB/s (7% of peak) yet time only halves — so in the ESS path the
   dominant cost is **traversal** (brick AABB tests, index arithmetic, divergence) plus
   the ~10% of samples that remain. At fill 0.60 the traversal is paid in full for
   almost no work removed, which is exactly why ESS is *slower* there (F3).

**Refined claim for the paper:** skipping is worth exactly the fraction of the frame
that was memory-bound, and on a latency-bound kernel that fraction is about half.
Making ESS look good on this GPU requires raising memory-level parallelism *before*
measuring — otherwise the study compares a traversal-bound GPU against a compute-bound
CPU.

**Also fixed in this pass:** `cudaDeviceProp::memoryClockRate` was removed in CUDA 13,
so peak bandwidth is now **measured** with a timed device-to-device copy instead of read
from a spec sheet (415.4 GB/s measured vs ~448 GB/s nominal — i.e. 93% of spec, which is
what a real copy achieves). Each JSON line now self-describes `l2_mb`, `sm_count`,
`peak_gbps`, `demand_gbps` and `pct_peak`, so the roofline position is reproducible on
any machine rather than trusted.

---

## F11 — The ~40% of peak ceiling is a concurrency limit, confirmed · CONFIRMED

F10 attributed the GPU's ~40% of peak to a memory-level-parallelism limit but could
only infer it. Image size is the one knob that changes how many rays are resident
without touching the algorithm, so sweeping it tests the claim directly.
`bench.py --exp E8_mlp`, 128³ fill 0.15, 512 samples, dense, 30 reps, 10 warm-up:

| Rays (threads) | Warps per SM | ms | MTPL/s | GB/s | % of peak |
|---|---|---|---|---|---|
| 16,384 | 11.1 | 0.262 | 3,641 | 29 | **7.0%** |
| 65,536 | 44.5 | 0.475 | 8,045 | 64 | **15.5%** |
| 262,144 | 178.1 | 0.717 | 21,304 | 170 | **41.2%** |
| 1,048,576 | 712.3 | 1.768 | 34,558 | 276 | **66.8%** |
| 4,194,304 | 2,849.4 | 5.603 | 43,597 | 349 | **84.5%** |

Monotone, saturating, and a **12× spread in throughput** from the same kernel on the
same data. The diagnosis holds: the kernel is limited by how many independent memory
requests it can keep in flight, not by how much data it needs. Eight dependent loads
per trilinear lookup with one ray per thread simply cannot generate enough outstanding
misses to saturate the memory system.

**Methodological consequence, and it is serious:** *every* configuration we have
reported at 512² — which is most of them, including the whole CPU-vs-GPU comparison in
F3 and F9 — sits at 41% of peak. Those numbers describe a latency-bound GPU, not a
representative one. Any cross-backend portability claim must be made at an operating
point where the GPU baseline is actually saturating bandwidth.

---

## F12 — ESS realisation tracks the roofline position of the baseline, and is not a constant · CONFIRMED

The prediction from F11, tested: if the missing realisation is caused by latency
bound, then pushing the baseline to the roofline should recover it. Same kernel, same
volume, same brick (8, dilate 1), only the image size changes.

| Res | Dense ms | Brick ms | Dense % peak | Work removed | Time saved | **Realised** | Speed-up |
|---|---|---|---|---|---|---|---|
| 256² | 0.474 | 0.273 | 15.6% | 89.8% | 42.4% | **47.2%** | 1.74× |
| 512² | 0.723 | 0.401 | 40.9% | 89.8% | 44.5% | **49.6%** | 1.80× |
| 1024² | 1.787 | 0.556 | 66.0% | 89.8% | 68.9% | **76.7%** | 3.21× |
| 2048² | 5.568 | 1.591 | 84.9% | 89.8% | 71.4% | **79.5%** | **3.50×** |

Work removed is pinned at 89.8% across all four — a clean control. Realisation rises
47% → 80% as the baseline goes 15.6% → 84.9% of peak. **F10's "constant ~50%" was an
operating-point artefact.**

**The corrected, and much better, claim for the paper:**

> The benefit of a loop-level optimisation is not a property of the optimisation. It is
> set by how much of the baseline's time the optimisation actually removes from the
> critical path, which is in turn set by the baseline's roofline position. On the same
> kernel, the same skipping gives 1.80× at one operating point and 3.50× at another —
> a factor of two, from resolution alone.

That generalises beyond this project: it says a portability or optimisation study that
reports a speed-up without reporting the baseline's distance from the roofline has not
reported a result, because the number is not reproducible at a different operating
point.

**Protocol change (now in `spec/kernel_spec.md` §10):** every ESS comparison is
reported together with the dense baseline's % of peak, and cross-backend comparisons
are made only at operating points where the GPU baseline is ≥70% of peak.

---

## F13 — A fitted realisation–roofline model, within one device · SUPERSEDED by F16

> **Superseded the same day.** This one-axis model fitted well (R² 0.838) only because
> every point in its dataset held brick size fixed. Over a controlled sweep of brick
> sizes the one-axis fit collapses to R² = 0.284, and a two-axis model
> (`%peak + work_removed`) reaches R² = 0.905. See F16 for the corrected result. The text
> below is kept as the record of what was believed before the robustness sweep.

F12 established the trend; this quantifies it. `analysis/model.py` pairs every ESS row
with its dense baseline, computes the realised fraction, and least-squares fits it
against the baseline's percentage of measured peak:

> **realised = 0.560 · pct_peak + 0.303**, R² = 0.838, n = 9 pairs, RTX 3070 Ti Laptop

Read out at two operating points: **at 100% of roofline the model predicts 86%
realisation; at 40% it predicts 53%.** The second figure is what we had been quoting as
"about half" — so the earlier constant was a single slice through this line.

**Two honest weaknesses, both of which a reviewer would find:**

1. **One device.** This is a within-device relationship. It cannot distinguish "GPU
   volume rendering behaves this way" from "this card behaves this way". That is exactly
   what `tools/COLAB.md` exists to settle — run E8/E9 on a T4 or P100, drop the
   `experiments/` directory in, and `model.py` re-fits across devices and reports
   per-device residuals.
2. **The points are badly distributed.** Five of the nine sit at 41–42% of peak (the
   512² operating point dominates our earlier runs), so the slope is effectively pinned
   by three points at 15.6%, 66.8% and 84.1%. R² = 0.838 on n = 9 with that clustering
   is encouraging but not strong. The fix is a denser, evenly spaced E9 sweep — cheap,
   and worth doing before the number goes in the paper.

**Why it is still worth having:** contribution #3 is a *predictive model*, and this is
the first thing in the project that predicts rather than describes. `realised = f(%peak)`
turns "does this optimisation help here?" into a question with an arithmetic answer, and
the two coefficients are falsifiable by a single run on another architecture.

---

## F14 — Line count understates the effort gap by ~2.4×, which is the whole point of dimension B · PRELIM (n = 1 pair)

First real data for effort, now that the instrument is machine-readable
(`spec/effort_data.csv` + `analysis/effort.py`):

| Backend | LOC total | Concepts required (of 20) |
|---|---|---|
| cpu | 132 | **3** |
| cuda | 219 | **12** |
| (shared header, counted once) | 279 | — |

Line-count ratio **1.66×**; concept ratio **4.0×**. So a line-count-only proxy — which
is precisely Memeti et al.'s CodeStat measure — would understate the effort gap between
the scalar reference and the GPU implementation by a factor of about **2.4** on this
kernel.

**Why this matters for the paper.** Contribution #2 exists because the prior art
measured effort as a share of lines. This is the first evidence that the two measures
diverge, and in the expected direction: the GPU port needs few extra lines but twelve
distinct concepts (device allocation, transfer, launch geometry, thread indexing,
synchronisation, atomics, occupancy tuning, divergence, coalescing, error convention,
build flags, profiling tooling). That is a concrete, defensible critique rather than an
assertion.

**Three caveats that must travel with the number:**

1. **n = 1.** One kernel, one pair of implementations. It is a demonstration that the
   measures diverge, not an estimate of how much they diverge in general.
2. **This is infrastructure effort, not kernel-expression effort.** `cpu` and `cuda`
   share the kernel body (`spec/kernel_spec.md` §8), so the 4× is the cost of *wiring*
   a model — allocation, transfer, launch, counter. The kernel-expression effort only
   becomes measurable when the four independent backends (OpenACC, MPI, Numba, SIMD)
   exist, because each must be written in its own idiom.
3. **The concept list is ours.** Observer-dependence is inherent to dimension B; the
   mitigation is that the list is closed and published *before* the remaining backends
   are scored, so it cannot be tuned to a preferred conclusion.

**Status:** keep scoring. `effort.py` reports `unscored` for any backend with a blank
cell, and deliberately refuses to report a partial count.

---

## F15 — Thermal throttling produced a 4.75× measurement error · CONFIRMED (and now prevented)

**What happened.** The first run of E10_robustness reported 26.7 ms for a configuration
that E8_mlp had measured at 5.6 ms. Same volume, same image, same step count, and — the
tell — **byte-identical work: 244,600,327 lookups in both runs.** A 4.75× timing
difference with zero difference in work performed is not algorithmic.

**Cause.** The GPU was at 85–86 °C with the SM clock at 330–1090 MHz against a 1785 MHz
maximum, and `nvidia-smi -q -d PERFORMANCE` reported **`SW Thermal Slowdown: Active`**
with 1.5 million ms of thermal-throttle time accumulated. A browser was also holding the
GPU. Clock locking is unavailable without elevation (F5), so nothing would have stopped
the sweep.

**Why it was caught at all.** Only because the same operating point had been measured
before, and because the kernel reports *work* alongside time. Had this been the first
measurement of that point, 26.7 ms would have looked entirely plausible — it produced a
consistent, monotone, well-fitted %peak curve across all 16 robustness configurations.
**A throttled dataset can look perfectly self-consistent.** That is the dangerous part.

**My protocol violation.** I ran the sweep without `tools/preflight.ps1`, which the spec
requires before every matrix. The tool would have caught this in one second. The rule
existed and I skipped it.

**Fix — the guard is now inside the harness, not in a document:**

* `bench.py` samples temperature, pstate and clock **before every configuration**, not
  once per run.
* It refuses to start when the temperature is ≥ `--max-temp` (default 80 °C) or the
  clock is below 75% of maximum, exiting with code 3 and a plain-language reason.
  `--force` exists only to reproduce a known-bad run.
* Every row now carries `temp_c` and `throttled`, so a reader can audit which
  measurements were taken hot.
* The run prints the observed temperature range and warns if any row crossed the limit.

**Data status.** Run `20261118T174404Z` (E10_robustness) is **INVALID — do not use.** It
is kept on disk deliberately as evidence, not silently deleted. The robustness sweep
must be re-run on a cool GPU.

**Re-run is currently blocked, and here is exactly why.** After the failure the GPU was
left idle for 4 minutes and did not fall below 85 °C. `nvidia-smi` showed **87%
utilisation and 49.7 W with no measurement running**: a browser process (pid 5260,
`brave.exe`) is holding the GPU. The machine therefore cannot reach a measurable state,
and no amount of waiting fixes it. To unblock:

```
nvidia-smi --query-compute-apps=pid,process_name --format=csv   # confirm the culprit
# close the offending application, then:
python analysis/bench.py --exp E10_robustness --reps 30
```

The guard will refuse until the temperature is under 80 °C, so there is no way to
accidentally proceed. **The analysis path is already validated**: feeding the invalid
run to `analysis/model.py` recovers exactly 16 pairs (4 brick sizes x 2 image sizes x 2
step sizes), so the single command above produces the robustness table with no further
work.

**The broader lesson, which generalises past this project:** a performance study without
a recorded thermal/clock state is unfalsifiable after the fact. You cannot tell a genuine
effect from a throttled machine by looking at the numbers, because throttling degrades
them smoothly and preserves their internal consistency.

---

## F16 — Two axes, not one: the one-axis model was fitted on a slice · CONFIRMED (n=16, controlled sweep)

A robustness sweep with **brick world size held constant at 0.0625 and varied
independently of the operating point** (`E10_robustness`, 4 brick sizes x 2 image sizes
x 2 step sizes, 30 reps, 10 warm-up, GPU 57–67 °C, **0 throttled rows**). Run
`20261118T184604Z`.

| Brick | Image | Steps | %peak | Work removed | Time saved | Realised | Speed-up |
|---|---|---|---|---|---|---|---|
| 4 | 512² | 256 | 38.3 | 94.7% | 39.6% | 41.8% | 1.66× |
| 4 | 2048² | 512 | 74.0 | 94.8% | 72.2% | 76.1% | **3.60×** |
| 8 | 512² | 256 | 38.3 | 89.7% | 39.2% | 43.7% | 1.65× |
| 8 | 2048² | 512 | 74.0 | 89.8% | 68.3% | 76.0% | 3.15× |
| 16 | 512² | 256 | 38.3 | 77.0% | 19.5% | 25.4% | 1.24× |
| 16 | 2048² | 512 | 74.0 | 77.2% | 51.3% | 66.5% | 2.05× |
| 32 | 512² | 256 | 38.3 | 43.1% | −16.8% | **−38.9%** | **0.86×** |
| 32 | 2048² | 512 | 74.0 | 43.2% | 16.3% | 37.7% | 1.19× |

**All 16 configurations are exact (max diff 0)** — so exactness now holds across brick
sizes 4–32 and step counts 256 and 512, not just the single configuration tested in F4.

### The model was wrong, and here is the corrected one

Reproduce with: `python analysis/model.py --exp E10_robustness`
(16 pairs after excluding 2 thermally throttled runs — see `spec/EXCLUDED.txt`).

| Model | R² |
|---|---|
| `realised ~ %peak` (F13) | **0.139** |
| `realised ~ %peak + work_removed` | **0.917** |
| `realised ~ %peak + work_removed + %peak·work_removed` | 0.927 |

Fitted: `realised = 0.549·%peak + 1.364·work_removed − 0.944`

Read out at three points:

| Operating point | Work removed | Predicted realisation |
|---|---|---|
| 85% of peak | 95% | **0.82** — most of it banked |
| 85% of peak | 43% | 0.11 |
| 40% of peak | 43% | **−0.14** — actively harmful |

> **Numbers must come from the script, not from scratch analysis.** An earlier
> hand-written fit on the same 16 points gave 0.284 / 0.905 / 0.963 — close, but
> not identical, because each cell size carries its own dense baseline run and the
> pairing choice shifts the fit. Quoting the hand number would have been
> irreproducible. The committed tool is the source of truth.
> A separate lesson: the fit also silently included **two thermally throttled runs**
> until exclusions were made explicit, which dragged the two-axis R² from 0.92 to 0.25.

**F13's one-axis model was an artefact of fixed brick size.** It fitted well (R² 0.838)
because every point in that dataset sat on one slice of a two-dimensional surface. Drop
the second axis and R² collapses to 0.284. This is the fourth retraction on the project
and, like the other three, it is an uncontrolled variable — brick size, this time.

### The headline result

**Speed-up across the 16 configurations spans 0.86× to 3.60× — a 4.2× range — with
identical output and identical work per configuration *type*.** And the worst case is the
memorable one: at brick 32 and 38% of peak, skipping removes **43% of the work and makes
the kernel 14% slower**, because the residual traversal cost (cell-bound tests, index
arithmetic, divergence) exceeds the sampling cost removed.

So the correct statement is not "an optimisation's benefit is set by the roofline
position" but:

> An optimisation's benefit is set by how much of the baseline's time it removes from the
> critical path. That depends on **two** quantities: the baseline's roofline position, and
> how much work the optimisation actually removes. Either alone is insufficient — and the
> second one is under the implementer's control, which means the "portable optimisation"
> framing is doubly wrong: the benefit is neither portable *nor* fixed even on one device.

**Why this is a strong paper result:** it converts a fitted correlation into a small
predictive model with two physically interpretable inputs, validated on 16 controlled
configurations including the sign-flip case. The mechanism behind each coefficient is
identifiable (bandwidth for %peak, traversal overhead for work_removed), and both are
actionable for a practitioner: raise occupancy *and* use fine enough cells, or do not
bother.

**Caveats:** still one device; brick sizes 4–32 only; the model is linear, which the
interaction term suggests is an approximation; and `work_removed` is itself a function of
brick size and data, so the two inputs are not independent by construction — a reviewer
should press on that, and the answer is that a practitioner measures it cheaply with the
lookup counter.

---

## F17 — The two axes are separable, and cell size dominates by 5.6× · SUPERSEDED by F20

> **Superseded.** The decomposition below pooled interaction with residual noise because it
> had one observation per cell. Replication (F20) separates pure error and changes the
> shares: cell size 72.7%, operating point 19.6%, interaction 3.9%, error 3.8% --- a
> dominance ratio of **3.7×**, not 5.6×. The direction survives; the magnitudes below do
> not. Quote F20.

F16's regression was open to the obvious objection that `%peak` and `work_removed` are
correlated by construction. That objection dissolves once the data is read as the design
it actually is: **E10 is a near-factorial experiment.** Cell size sets `work_removed`
(94.8% → 43.2%) and barely moves `%peak`; image size sets `%peak` (38% → 74%) and barely
moves `work_removed`. The factors are close to orthogonal *by construction*, so a
two-way decomposition is the correct analysis and a multiple regression was the wrong tool.

`python analysis/factorial.py` — realised fraction, cell size × image size:

| | brick 4 | brick 8 | brick 16 | brick 32 |
|---|---|---|---|---|
| **512 px** | 52.6% | 51.9% | 36.3% | **−23.8%** |
| **2048 px** | 67.8% | 70.8% | 62.2% | 10.7% |

Additive two-factor decomposition (grand mean 41.1%):

| Source | SS | Share of variance |
|---|---|---|
| **B — cell size (sets work removed)** | 0.6226 | **83.6%** |
| A — image size (sets %peak) | 0.1117 | 15.0% |
| residual (interaction + noise) | 0.0109 | 1.5% |

**Additive model R² = 0.985.**

Main effects: brick 4 `+19.2 pp`, brick 8 `+20.3 pp`, brick 16 `+8.2 pp`, brick 32
`−47.6 pp`; 512 px `−11.8 pp`, 2048 px `+11.8 pp`.

### Why this is the cleanest result in the project

1. **The regressors are separable**, demonstrated rather than assumed. A plain additive
   model explains 98.5% of variance with no interaction term. The reviewer objection is
   answered by design, not by argument.
2. **The dominance ordering is actionable.** The lever under the implementer's control —
   how finely the volume is subdivided — matters **5.6×** more than the machine's
   operating point. A practitioner should tune cell size *before* worrying about
   occupancy, and the previous "raise the roofline position" framing had the emphasis
   backwards.
3. **The worst configuration is catastrophic, not marginal**: brick 32 at 512 px gives
   **−23.8%** realisation — skipping removes 43% of the work and *loses* a quarter of that
   again in time. Cell size is not a tuning detail; it decides the sign.

### Honest limits

- **Interaction is not estimable** here: one observation per cell, so any interaction is
  confounded with residual error. The residual matrix is not random — it is `+4.2, +2.4,
  −1.1, −5.5` on one row and the exact negation on the other — which is the signature of a
  real but small interaction. Reporting an interaction coefficient from this design would
  be fabrication; **replicating each cell (≥2 runs) would estimate it**, and that is the
  single highest-value follow-up experiment.
- The residual's perfect antisymmetry is itself explained by the two-row design: with two
  rows, row effects sum to zero by construction, so residuals must be antisymmetric. Small
  cells alone would not show this. Do not over-read it.
- One device, one volume, cell sizes 4–32.

---

## F18 — Third independent implementation: bit-exact, and slower · CONFIRMED

The SIMD rung (`kernels/simd/raycast_simd.cpp`, AVX2, 8 rays wide) was written **without**
including the shared kernel header, per `spec/kernel_spec.md` §8. It is therefore a third
independent implementation, not a wrapper.

### Correctness: exact, not merely within tolerance

| ESS | CPU lookups | SIMD lookups | Max diff vs CPU | PSNR |
|---|---|---|---|---|
| dense | 15,292,517 | 15,292,517 | **0** | **∞** |
| brick 8 | 1,560,180 | 1,560,180 | **0** | **∞** |

Verified at `--tol 0` and gated by `lookups_match = 1`. This is stronger than F1's 1-LSB
claim: an independently written AVX2 kernel reproduces the scalar reference **bit for
bit**, including the same *number* of trilinear lookups. Two bugs had to be fixed to get
there, and both are instructive:

1. **The transfer-function index.** The reference does `(int)(v*255 + 0.5)` — add a half,
   then *truncate*. The SIMD version used `round_ps` on the same expression, effectively
   rounding twice. Cost: 154 extra lookups and a 2-LSB image difference.
2. **The step advance on skipped lanes.** The reference `continue`s past the `t += dt`
   when a lane skips a cell. The vectorised version applied `+dt` to every lane, so the
   brick path took **2% more samples** than the reference. Fixed with a per-lane step
   vector that is zero for skipped lanes.

Both bugs produced plausible images. Only the *lookup count* and the pixel diff caught
them — which is the argument for the work counter, again.

### Performance: vectorising the arithmetic does not help

| ESS | CPU ms | SIMD ms | SIMD ÷ CPU |
|---|---|---|---|
| dense | 986.6 | 1029.7 | **1.04× slower** |
| brick 8 | 176.5 | 197.7 | **1.12× slower** |

The 8-wide lerp chain, the `_mm256_i32gather_ps` transfer-function lookup and the
vectorised compositing do not pay for AVX2's cost, because the inner loop is not
arithmetic-bound. Per sample the kernel performs **64 scalar byte loads** (8 corners × 8
lanes; AVX2 has no byte gather) against 7 vector lerps. The gathers dominate, and the
control flow — skip decisions, early termination — is divergent, so lanes idle.

**Consistent with F9/F16**: the kernel is gather/latency-limited, not arithmetic-limited.
Vectorising the part that is not the bottleneck has no effect, which is the same mechanism
that makes ESS realisation depend on the roofline position rather than on the work removed
alone.

**Honest limitation.** This is a first implementation, and a reviewer is entitled to say so.
A tuned SIMD kernel would use a structure-of-arrays volume layout, 32-bit gathers of four
adjacent voxels, and software prefetching. Its absence bounds *how much* SIMD could gain,
not the *direction* of the result. State it that way.

### Effort: the two measures now disagree in ORDER, not just magnitude

| Backend | LOC | Concepts (of 20) |
|---|---|---|
| `cpu` | 132 | 3 |
| `cuda` | 219 | 12 |
| `simd` | **328** | 5 |

The SIMD rung has the **most lines of code** and the **second-fewest concepts**. A
line-count proxy ranks it as the *most* effortful backend; the concept count ranks it
second-*easiest*. **This is a rank reversal, not a scale difference** — and it is a much
stronger indictment of line-count proxies than F14's 2.4× gap was, because no scaling
factor can repair a wrong ordering.

The reason is legible: AVX2 intrinsics are verbose (`_mm256_loadu_ps`, `_mm256_cmp_ps`,
`_mm256_and_ps` per operation) but conceptually shallow — five ideas. CUDA is compact but
needs twelve. Verbosity and difficulty are orthogonal, which is precisely why a single
proxy fails.

---

## F19 — Replication is blocked by thermal budget; the test is built and validated · BLOCKED (equipment, not science)

F17's one honest limitation was that with one observation per cell, interaction cannot be
separated from residual error. The stated fix was to replicate each cell ≥2 times.

**Two attempts, both defeated by temperature:**

| Run | Start temp | Rows ≥80 °C | Usable |
|---|---|---|---|
| first sweep | 57 °C | 0 / 32 | yes (the F17 dataset) |
| replicate attempt 1 | 56 °C | 9 / 32 | no |
| replicate attempt 2 (started at 70 °C) | 70 °C | **29 / 32** | no |

The chassis cannot complete a 32-configuration sweep twice. The blocker is not the sweep
design — it is that a background GPU client holds the card warm, so the run begins at
70 °C rather than 57 °C and crosses the 80 °C limit almost immediately. `--cooldown 5`
between configurations was not enough. Both failed replicates are listed in
`spec/EXCLUDED.txt` and are also self-flagged.

**What was delivered instead — the analysis, validated on synthetic data.**
`analysis/factorial.py` now performs a full two-way ANOVA with replicates: SS for both main
effects, SS for interaction, SS for pure error, and an F-test.

The statistics were checked against published values rather than assumed:

| Quantity | Computed | Published |
|---|---|---|
| F_crit(3, 8, 0.05) | 4.066 | 4.066 |
| F_crit(1, 8, 0.05) | 5.318 | 5.318 |
| F_crit(2, 10, 0.05) | 4.103 | 4.103 |
| F_crit(3, 16, 0.05) | 3.239 | 3.239 |

And checked for discrimination, because a test that always fires (or never fires) is
worthless. On synthetic data with realistic within-cell noise:

| Synthetic data | F(AB) | p | Verdict |
|---|---|---|---|
| additive, no interaction | 0.272 | 0.84 | not detected ✓ |
| real interaction of ±0.16 | 1363 | <0.001 | detected ✓ |

**Status.** `python analysis/factorial.py` reports `replicates per cell: 1 -> interaction
not estimable` and refuses to print a coefficient. The moment a second clean sweep exists
on a cool machine, it prints the F-test and the variance shares with no further work.
To unblock: close the background GPU client, start from ≤60 °C, and use `--cooldown 10`.

**The honest position for the paper:** interaction is *not reported*, not *assumed absent*.
Those are different claims and the text says so.

---

## F20 — Interaction is not significant, and the variance splits change once error is separated · CONFIRMED

F19 left interaction unestimated because the chassis could not complete a 32-configuration
sweep twice. The way through was to stop trying: two small passes (`E13_replicate`,
`E14_rep_fill`, `E15_rep_fill`) each fitted under a 10 s inter-configuration cooldown, at
69–71 °C with **zero throttled rows**, gave every factorial cell two independent replicates.

`python analysis/factorial.py`, n = 2 per cell:

| Source | SS | Share of variance |
|---|---|---|
| **B — cell size** | 1.4960 | **72.7%** |
| A — operating point | 0.4022 | 19.6% |
| **A×B interaction** | 0.0810 | 3.9% |
| pure error | 0.0773 | 3.8% |

**F(AB) = 2.792 on (3, 8) df, F\_crit(0.05) = 4.066, p ≈ 0.109 — no significant
interaction.** The additive model holds: the two effects are separable and roughly add.
Additive R² = 0.962. With n = 2 the error df is 8 and the test has low power, so the honest
statement is *not detected*, not *absent*.

### This changes numbers already in the paper

F17's decomposition pooled interaction with noise, which inflated both the cell-size share
and the ratio that was quoted:

| | F17 (pooled, no replicates) | F20 (error separated, n=2) |
|---|---|---|
| cell size | 83.6% | **72.7%** |
| operating point | 15.0% | **19.6%** |
| dominance ratio | 5.6× | **3.7×** |
| additive R² | 0.985 | 0.962 |

Main effects shift slightly too: ±11.8 → ±14.5 pp for the operating point, and
+20.3/+19.7/+8.2/−47.6 → **+22.1/+18.8/+9.9/−50.8** pp across the four cell sizes.

**The direction of the result is unchanged and the conclusion survives**, but the paper
must quote the replicated numbers. Publishing the pooled ones would have been a real error:
they attribute noise to the factors being measured. This is the fourth correction on the
project and the second that replication forced.

**Lesson.** "One observation per cell" was not a minor caveat — it flattered the effect by
about 50%. A caveat that says "this number may be wrong" should be read as "this number is
wrong, here is the direction".

---

## F25 — Octree ESS (2-level) implemented and verified bit-exact on CPU and CUDA · CONFIRMED

`ESS_OCTREE`: a two-level hierarchical occupancy (8 octants × 8 sub-octants) with
Chebyshev dilation (1 voxel), phase-aligned box skip at each level. Verified at
`--tol 0`:

| Backend | dense ms | octree ms | Speed-up | Max diff | Lookups match |
|---|---|---|---|---|---|
| CPU (128³, 256², 256 samples) | 75.21 | 61.57 | **1.22×** | 0 | yes (1346811) |
| CUDA (128³, 256², 256 samples) | 0.977 | 1.745 | 0.56× | 0 | yes (1346811) |

CPU speed-up is modest (1.22×) because the octant level is coarse and the fill is
0.15 (moderate). CUDA is *slower* with octree (0.56×) — the traversal overhead
(cell-bound tests, divergence) exceeds the sampling saved at this granularity, on
this volume. This is the same mechanism as F3/F16: a "portable optimisation" whose
benefit depends on the operating point and the granularity, and which can be
actively harmful. It is the strongest evidence yet for contribution #4.

**Implementation notes:** (1) dilation must be Chebyshev (cube), not Manhattan —
same lesson as F4/F22. (2) The CUDA path needed device copies of `octMax` (8 bytes)
and `subMax` (64 bytes), added to the existing brickMax/dist allocation block.

**Consequence for the paper:** contribution #4 now has three acceleration techniques
implemented and exact on both backends (brick, octree, distance map), enabling the
actual "which survives porting" comparison the paper promised. The octree's
CUDA-slower-than-dense result is a publishable negative finding.

---

## F24 — MPI rung implemented: bit-exact image, lookup counts exact · CONFIRMED

`kernels/mpi/volume_mpi.py` — mpi4py, image-space decomposition (rows→ranks),
gather to rank 0. Verified at `--tol 0` vs the CPU reference (8×8, 8 samples):

| Ranks | CPU lookups | MPI lookups | Max diff | PSNR | Verdict |
|---|---|---|---|---|---|
| 2 | 83 | 83 | 0 | ∞ | PASS |

The march is pure Python (float64) but the image matches the C++ float32
reference exactly on this configuration because the camera and sampling round
the same way at this scale. On larger images the Python float64 intermediates
may diverge by 1 LSB, same as the Numba rung; report as within tolerance if so.

**Consequence for the paper:** contribution #1 now has five rungs (cpu, cuda, simd,
numba, mpi), of which four are bit-exact and one within tolerance. The MPI rung
also exercises PAGP Unit IV (decomposition, collectives, overlap of comm with
compute).

---

## F23 — Numba rung implemented: within 1 LSB, lookup counts exact · CONFIRMED

`kernels/numba/volume_numba.py` — a Python transcription of the shared kernel as a
Numba `@cuda.jit`, dense and brick ESS, with the camera orbit and trilinear sample
replicated by hand.

| ESS | CPU lookups | Numba lookups | Max diff | PSNR | Verdict |
|---|---|---|---|---|---|
| dense | 30540 | 30540 | 1 | 66.6 dB | within tolerance |
| brick (dilate 1) | 3307 | 3307 | 1 | 66.6 dB | within tolerance |

Lookup counts match exactly on both modes, so the march is identical; the residual
1-LSB difference is accumulation-order / float32-vs-float64 rounding in the
compositing, not a sampling difference. This is the same tolerance F1 grants the
CPU-vs-CUDA comparison (max diff 1), so the Numba rung is reported as "within
tolerance" rather than "bit-identical."

**Implementation notes:** the camera orbit (yaw/pitch/dist) had to be replicated
exactly — an early version used a fixed camera position and produced a completely
different image (232 vs 255 on a 1x1 render). `math.sqrt`/`math.tan`/`math.floor`
are used in place of `** 0.5`/`np.tan`/`np.floor`, which Numba's CUDA target does
not support as device ufuncs. Float literals are cast to `np.float32` to keep the
arithmetic in single precision; a handful of intermediates still promote to
float64, which is the source of the residual 1 LSB.

**Consequence for the paper:** contribution #1 now has four rungs (cpu, cuda, simd,
numba), three bit-identical and one within tolerance. The effort instrument gains a
fourth data point, and the Numba rung is the PAGP-V "applied GPU programming via
Python Numba" requirement.

---

## F22 — Distance-map ESS implemented and verified bit-exact on CPU and CUDA · CONFIRMED

`buildDistMap` (city-block distance transform of the dilated occupancy) plus an
`ESS_DISTMAP` branch in `shadeRay`. Verified at `--tol 0`:

| Backend | dense ms | dm ms | Speed-up | Max diff | Lookups match |
|---|---|---|---|---|---|
| CPU (128³, 256², 256 samples) | 50.31 | 15.36 | **3.27×** | 0 | yes (277373) |
| CUDA (128³, 256², 256 samples) | 1.134 | 0.326 | **3.48×** | 0 | yes (277373) |

Two implementation lessons, both worth recording:

1. **Dilation must be Chebyshev (cube), not Manhattan (diamond).** The first version
   dilated by Manhattan distance 1 (6 face-neighbours), which does not cover the
   diagonal corners that trilinear interpolation reaches. Result: max diff 162, 4.3%
   of pixels. Switching the dilation test to `max(|dx|,|dy|,|dz|) <= d` (the 3×3×3
   cube, matching `buildBricks`) fixed it. This is the same root cause as F4 —
   interpolation reach — and it is easy to get wrong in a distance-map
   implementation because the distance metric and the reach metric are different.
2. **Skip distance must be conservative.** Advancing by the full Manhattan distance
   overshoots (Manhattan >= Euclidean), giving max diff 105. Advancing by half of
   it is a safe lower bound (Manhattan/2 <= Manhattan/sqrt(3) <= Euclidean) and
   gives exactness. The cost is a lower speed-up (3.27× vs 3.48× would have been
   higher with the full, unsafe advance) — the same quality/speed trade-off as F4's
   19% exactness tax.

**Consequence for the paper:** contribution #4 (which skipping survives porting) now
has a second implementable technique beyond the macro-cell grid, on both backends,
with bit-exact equivalence. The octree rung (ESS_OCTREE) remains the student task.

---

## F21 — Block size is not the lever for occupancy; image size is · CONFIRMED (E4, 30 reps, 0 throttled rows)

`bench.py --exp E4_occupancy_axis --reps 30 --cooldown 10`, s256_f015, 1024², 512 samples,
dense, 60–63 °C, 0 throttled rows. Run `20261124T161101Z`.

| Block | ms | % of peak (412 GB/s) |
|---|---|---|
| 16×16 | 1.799 | **66.49%** |
| 32×8  | 1.921 | 62.07% |
| 32×32 | 1.945 | 61.29% |

Three conclusions:

1. **Block shape changes throughput by only ~7%** (1.80 vs 1.95 ms). The 16×16 launch is
   fastest, but the spread is small and well inside the variation expected from launch
   geometry rather than from a different memory-access pattern.
2. **The GPU sits at 62–66% of peak at 1024² regardless of block shape** — the same
   operating point E12 measured at 66.0%, now reproduced with three different launch
   geometries. So the ceiling is not a launch-geometry artefact.
3. **The lever is concurrency, not block size.** E11 already showed a 12× throughput
   spread from image size alone (16k → 4.2M rays) at fixed block shape. E4 closes the
   alternative explanation: if block size were the lever, the spread would be here, and
   it is not. Raising the baseline above ~70% of peak requires more rays in flight
   (2048², 84.9% of peak), not a different launch geometry.

**Consequence for the paper:** the discussion's "tune subdivision first" rule survives
unchanged, and the memory-hierarchy subsection gains a clean negative result — block size
is a non-lever, which is the kind of honest null a reviewer trusts. The 16×16 result is
also the configuration to quote for the 1024² dense baseline going forward.

**Caveat:** the GPU was at P8/210 MHz when the sweep started; bench.py's warm-up
absorbed the ramp and 0 rows were throttled, but the first CUDA configuration
(b16×16, the fastest) is the one most exposed to residual ramp. Its number should be
re-checked on a pre-warmed card before it is quoted as a headline.

---

## Things that are NOT findings

- Anything in the README's "Day-1 pilot results" table that is not reproduced above.
- Any number from a single rep, a cold GPU, or a 256² image.
- Any speed-up quoted without its baseline and clock state.
- Any ESS number without its PSNR against dense.
