# Kernel specification — FROZEN

Agreed by all three on ______ (date). **Nothing here changes after that date.**
Anything not in this document is Future Work. Purpose: stop the thing that kills
semester projects — scope that grows one reasonable-looking decision at a time.

---

## 1. The kernel

Trilinear-sampled **direct volume rendering** (DVR) by ray marching with
front-to-back compositing.

- Volume: cubic, `n³` voxels of `uint8` intensity, world extent `[0,1]³`.
- Camera: perspective, `fovY` configurable, positioned by yaw/pitch/orbit radius
  around the volume centre.
- Transfer function: **1-D lookup**, `kTFSize = 256` RGBA float entries.
  Two are provided: grayscale (default) and a contrast ramp for figures.
- Sampling: trilinear interpolation; step `dt = 1/samples` world units.
- Compositing: `C += T·α·c`, `T *= (1-α)`, early termination at `T < 1e-3`.
- Empty-space skipping (ESS): **four variants**, all optional at runtime:
  `dense` (none), `brick` (uniform macro-cells, worked reference),
  `octree` (2-level hierarchical, **implemented and verified bit-exact**),
  `distmap` (city-block distance maps, **implemented and verified bit-exact**).

**Not in scope.** No shadowing, ambient occlusion, gradient-based lighting,
multi-volume compositing, temporal reprojection, foveation, or differentiable
rendering. Adding any of these changes the paper's independent variables and is
therefore Future Work.

## 2. Hard constraints

1. **`alpha(0) == 0` exactly.** ESS correctness depends on it: a cell whose
   maximum intensity is 0 is skipped, which is only sound if it contributes no
   opacity. Any TF you experiment with must keep this invariant, or ESS results
   become wrong rather than merely approximate.
2. **No fast-math** (`--use_fast_math`, `/fp:fast`, `-ffast-math`). The paper
   claims numerical agreement between backends; fast-math voids it.
3. **Identical arithmetic across backends.** `kernels/common/raycast_kernel.hpp`
   is included by every backend. If a backend needs a different implementation
   to hit performance, it must be a *separate, named variant* — not a silent
   divergence in the shared path.
4. **Single precision** everywhere except the accumulated radiance, which is
   float. Do not mix in doubles; it changes the equivalence tolerance.

## 3. ESS correctness — two rules that are not optional

**Supersedes the original §3, which said ESS is inherently lossy. It isn't; a naive
implementation is. See finding F4.**

A naive skip is lossy for **two independent reasons**, and fixing only one leaves the
image wrong:

1. **Sample-phase decoherence.** Jumping to `brickExit + dt/2` re-phases the march, so
   the skipping and dense paths then sample the volume at *different positions* and can
   never agree, however good the occupancy mask is.
   **Required fix:** land on the next point of the same global grid the dense march
   uses, `t = t0 + k·dt`, never an arbitrary offset.
2. **Interpolation reach.** Trilinear sampling reads one voxel past the cell boundary,
   so a sample inside a nominally empty cell can still pick up a non-empty neighbour.
   **Required fix:** the occupancy test must be conservative by **at least one voxel**
   (`Volume::buildBricks(brick, dilate >= 1)`).

With both, ESS is **exactly** image-identical to dense (max diff 0, PSNR = ∞) at
measured 2.17× / 1.67× / 0.64× speed-up on fill 0.05 / 0.15 / 0.60.

Rules that follow:

- **Every ESS implementation — octree, distance map, or any future variant — must
  satisfy both rules**, and must be verified with `analysis/imgdiff.py` against dense.
  An ESS variant that is not exact is a finding, not a shortcut.
- Report **exactness explicitly** in the results table (max diff and PSNR vs dense).
  "0 / ∞" is a selling point; a silent 38-level max diff is a rejection.
- **Exactness has a price**: ~19% of the skip benefit is forfeited (2.67× → 2.17× at
  fill 0.05). Report the lossy-fast and exact variants separately — it is a genuine
  quality/speed knob.
- Equivalence is claimed **within** an ESS mode and, given exactness, **across** ESS
  modes to the dense reference.

## 4. Fixed independent variables

| Variable | Values | Why |
|---|---|---|
| Volume resolution | 128³, 256³, 512³ | bandwidth vs capacity |
| Fill ratio | 0.05, 0.15, 0.30, 0.60 | **the ESS lever** |
| Image plane | 512², 1024², 2048² | ray count vs per-ray cost |
| Samples per edge | 256, 512, 1024 | step size / quality |
| ESS mode | dense, octree, distmap | algorithm axis |
| ESS cell size | 4, 8, 16, 32 | tuning axis |
| CUDA block | 64, 128, 256, 512 threads (1-D, 2-D) | occupancy axis |
| MPI ranks | 1, 2, 4, 8 | decomposition axis |
| Microarchitecture | Pascal P100, Turing T4, Ampere 3070 Ti | the portability axis |

Anything not in this table is not an independent variable, and a result that
sweeps it belongs in an appendix at most.

## 5. Fixed dependent variables

| Metric | Instrument | Unit |
|---|---|---|
| Frame time | median + IQR over ≥30 reps, ≥10 warm-up discarded | ms |
| **Throughput** | **executed trilinear lookups ÷ time (built into the kernel)** | **MTPL/s** |
| **Work** | **executed trilinear lookups per frame** | **lookups** |
| **Realised fraction** | time saved ÷ work removed | % |
| **Demand bandwidth** | `lookups × 8 B ÷ time` (8 uint8 voxels per lookup) | GB/s |
| Roofline position | demand bandwidth ÷ device peak (3070 Ti ≈ 448 GB/s) | % |
| Occupancy | ⚠️ `ncu` unusable here (GPU counters need elevation, F8) | — |
| Divergence | ⚠️ unavailable, same reason | — |
| Image error | `analysis/imgdiff.py` vs dense, zero-tolerance gate | max diff, PSNR |
| Energy | `nvidia-smi` power sampling × time | J/frame |
| Effort | see `effort_metric.md` | LOC, concepts, hours |

**On the two unavailable metrics:** `ncu` cannot launch the target on this machine
(finding F8). Do not report occupancy or divergence figures you could not measure —
quoting them from a blog post is fabrication. Either obtain an elevated session, or
state the gap in Threats to Validity and substitute the demand-bandwidth estimate,
which is measured and honest. MTPL/s is the primary throughput metric precisely
because it does not need a privileged counter.

## 6. The equivalence tolerance

**Two distinct claims.** Keep them apart in the paper:

1. **Cross-backend:** `max |Δ| ≤ 1` in 8-bit levels, versus the CPU reference, same
   ESS mode and identical parameters. Justification: both sides accumulate float
   radiance in a different order and round once to 8 bits, so an occasional 1-LSB
   difference is expected and harmless. A tolerance of 2+ would hide real bugs; 0
   would fail on legitimate rounding. Stated in the paper as a *declared tolerance*,
   not as "identical output".
2. **Cross-ESS:** `max |Δ| = 0` against dense — i.e. **exact**, not tolerated.
   Achieved once the two rules in §3 are followed (finding F4). This is a stronger
   claim than (1) and must be described as identity, not as a tolerance.

A tolerance is a concession, not a feature. Do not let (1) drift into (2)'s slot.

## 7. Change process

If something in this document turns out to be wrong: write it in `LOGBOOK.md`
with the date and the evidence, get all three to agree, and edit this file with a
changelog line. Do **not** silently change a parameter and re-run — that is how a
paper acquires results that cannot be reproduced.

## 8. Backend independence — the rule that keeps the effort metric honest

`kernels/common/raycast_kernel.hpp` is shared **only** by `cpu` and `cuda`. Every
other backend must be written **in its own idiom**, as a practitioner of that model
would write it:

| Backend | Must NOT do this | Must do this |
|---|---|---|
| OpenACC | call the shared device function | plain C++ loop nest + `#pragma acc` directives |
| MPI | include the shared header's marching loop | its own ray loop, image-space decomposition, `Isend`/`Irecv` |
| Numba | call into C++ | Python `@cuda.jit` kernel |
| SIMD | reuse the scalar loop | Highway vectors |

**Why this matters.** If every backend simply called the same shared C++ function,
the effort metric would measure only how hard it is to *wire up* a model — not how
hard it is to *express* the kernel in that model. That would rig the result in
favour of whichever models happen to fit our existing C++ shape, and a reviewer
would be right to reject it.

The consequence to accept: **the shared header is a convenience for two of six
backends, and the equivalence check becomes more valuable, not less** — the other
four are independent implementations that must still agree with the reference to
within 1 LSB. That is a much stronger claim than "we copy-pasted the maths".

The shared-header LOC is reported once as `COMMON` and never charged to a backend
(see `analysis/effort.py`). Per-backend kernel lines are counted only between
`RP_KERNEL_BEGIN` / `RP_KERNEL_END` markers — explicit, not regex-guessed.

## 9. Changelog

| Date | Change | Evidence |
|---|---|---|
| 2026-11-18 | Initial freeze | agreed by all three |
| 2026-11-18 | §3 rewritten: ESS is **not** inherently lossy. Two mandatory rules — phase-aligned skip and ≥1-voxel-dilated occupancy — make it exactly image-identical to dense | finding F4; max diff 217 → 0, PSNR 37.9 dB → ∞, speed-up retained at 2.17× |
| 2026-11-18 | §6 split into a cross-backend tolerance (1 LSB) and a cross-ESS identity claim (0) | findings F1 and F4 |
| 2026-11-18 | §8 added: backend independence, to stop the effort metric measuring wiring instead of expression | finding F6 |

> §3's original text said ESS "is not image-neutral". That was true of the naive
> implementation and false of a correct one. The correction is recorded here rather
> than quietly deleted, per §7.

## 10. The operating-point rule (added after F11/F12)

Findings F11 and F12 measured a twelvefold throughput spread from the same kernel on the
same data, purely from changing the image size — because that changes how many rays are
resident. The GPU dense path sits at 41% of measured peak at 512², 66% at 1024² and 85%
at 2048². Consequently:

1. **Every result row reports the dense baseline's percentage of measured peak**
   (`pct_peak` in `results.csv`). A speed-up without it is not reproducible.
2. **Cross-backend comparisons are valid only where the GPU baseline is ≥70% of peak.**
   Below that, the GPU is latency-bound and the comparison measures the operating point
   rather than the programming model. For this kernel that means **≥1024²**, or an
   equivalent increase in concurrency.
3. **ESS comparisons likewise.** At 512² ESS realises ~50% of its removed work; at
   2048² it realises ~80%. Quoting the first as if it characterised ESS would be wrong
   by a factor of two in speed-up (1.80× vs 3.50×).
4. **Peak bandwidth is measured, not assumed.** The CUDA binary times a device-to-device
   copy at startup and reports `peak_gbps` (415 GB/s on the 3070 Ti laptop, ~93% of the
   ~448 GB/s nominal). CUDA 13 removed the clock-rate fields that would have allowed
   computing it from `cudaDeviceProp`.
5. **If a conclusion depends on the operating point, say which one.** The honest form is
   "at 41% of roofline, ESS realises 50%; at 85%, it realises 80%", not "ESS realises
   50%".
