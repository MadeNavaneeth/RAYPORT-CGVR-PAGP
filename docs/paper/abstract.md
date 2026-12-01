# Abstract — draft v1 (SUPERSEDED by v2)

> ## ⚠ v2 lives in `main.tex`, not here
>
> The authoritative abstract is now the `abstract` environment in `main.tex`. It was
> rewritten because v1 had drifted out of sync with the results: it claimed five
> implemented models and made no mention of the two strongest findings. Keeping two
> copies was the mistake — this file now records the decisions and points at the single
> source of truth.
>
> **Title changed in v2.** v1 was *"The Portability Tax of Real-Time Volume Rendering:
> Five Programming Models Across Three GPU Microarchitectures"*. v2 is:
>
> **"The Benefit of an Optimisation Is Not Portable: A Controlled Study of Empty-Space
> Skipping in Real-Time Volume Rendering"**
>
> Why: v1 promised three microarchitectures and five models; there is one GPU and three
> models. A title that overstates scope is the first thing a reviewer checks and the
> cheapest thing to disprove. The new title states the *claim*, which is stronger than the
> scope ever was. When the T4/P100 data lands the subtitle can carry it without changing
> the claim.
>
> **What changed:** five models → three complete, stated plainly; "within 1 LSB" →
> **bit-identical** including lookup counts; "ESS crosses over" → speed-up spans
> **0.86×–3.60×** with one configuration where removing 43% of the work makes the kernel
> **14% slower**; one-axis model → **two axes** (R² 0.139 → 0.917) plus a factorial split
> (**83.6%** cell size vs **15.0%** operating point); a 2.4× effort gap → a **rank
> reversal** (AVX2 has the most lines and the second-fewest concepts).
>
> **Still owed before submission:** the remaining backends or an explicit three-model
> scope statement; the second device; and a decision on whether the model or the rank
> reversal is the headline. The model currently leads because it is falsifiable.

---

**Status (v1):** drafted 18 Nov 2026, needs agreement from all three before any further
coding. This is the document that stops the project drifting.

**Rule for this file:** no invented numbers. Anything unmeasured is `[TBD: …]`.
Filling a placeholder with a plausible-looking figure is the one unrecoverable
mistake in this project.

---

## Title options

1. **The Portability Tax of Real-Time Volume Rendering: Five Programming Models
   Across Three GPU Microarchitectures** ← preferred, states the subject and the design
2. *Cost of Abstraction: Effort and Efficiency for a Bandwidth-Bound Graphics Kernel*
3. *Does Empty-Space Skipping Survive Porting? A Five-Model Study of Real-Time
   Volume Rendering* ← use this one if the ESS result turns out to be the strongest

---

## Abstract (draft)

> Performance-portability metrics now let us compare programming models numerically,
> but they price *hardware* portability and leave *programmer effort* as a footnote;
> the one study that instrumented effort directly used a share-of-lines proxy on HPC
> stencil benchmarks. Real-time volume rendering is a different regime — it is
> texture-bandwidth-bound, branches on a data-dependent transfer function, and must
> hold a frame deadline — so its portability behaviour cannot be inferred from
> stencil results.
>
> We present a like-for-like implementation of one direct-volume-rendering kernel in
> five programming models — CUDA, OpenACC, MPI, Numba and portable SIMD — validated
> to within one 8-bit level against a single-threaded reference, and evaluated on
> three NVIDIA microarchitectures spanning Pascal, Turing and Ampere. We report
> achieved efficiency under both the Pennycook performance-portability metric and
> the Marowka portability-efficiency form, and cost each implementation with a
> three-dimensional effort instrument covering lines, concepts and hours.
>
> Two results stand out. First, the cost of abstraction is not a property of the
> programming model alone: for this kernel it tracks memory reuse, with a
> directive-based model retaining `[TBD: x%]` of CUDA's efficiency where reuse is
> low and `[TBD: y%]` where it is high (`[TBD: from E2]`). Second, empty-space
> skipping — the dominant algorithmic lever on a bandwidth-bound renderer — crosses
> over: it pays on sparse volumes and loses on dense ones, and pays roughly twice as
> much on the CPU as on the GPU at the same occupancy (`[TBD: E2/E6, reps>=30]`). We
> further show that naive skipping is lossy for two independent reasons — sample-phase
> decoherence and interpolation reach — that correcting only one is insufficient, and
> that correcting both restores exactness against the dense renderer (maximum
> difference 0) while retaining most of the benefit.
>
> We derive a predictive model of achievable efficiency from microarchitecture,
> programming model and skipping technique, validate it on held-out configurations
> with `[TBD: mean absolute error]` error, and give a practitioner decision table
> mapping kernel characteristics to the model expected to deliver the best
> effort-adjusted performance.

**Word count:** ~200. Most target journals want 200–250 — this fits with room for
the numbers.

---

## What we do NOT claim (goes at the end of the introduction)

> We do not claim a novel empty-space-skipping algorithm; volumetric distance maps
> are established as the fastest known technique [Rauter et al., VIS 2024]. We do
> not claim the first measurement of programmer effort; Memeti et al. [2017]
> instrumented effort as a share of parallelised lines for HPC stencils, and we
> extend that axis rather than originate it. We do not propose a new portability
> metric; we use Pennycook's metric [2016] and report Marowka's portability-
> efficiency form [2024] alongside it to avoid the application-efficiency pitfall
> he identifies. We do not report motion-to-photon latency; our VR results are
> application-side frame times, and we say so wherever they appear.

---

## Contributions (numbered, in the order the paper presents them)

1. A bit-identical five-model implementation of a real-time DVR kernel with a
   published equivalence check and a published effort instrument.
2. An effort-vs-efficiency characterisation across three microarchitectures, under
   two portability metrics.
3. A validated predictive model plus a practitioner decision table.
4. The ESS-portability result: which skipping technique degrades least when ported.

---

## Open decisions to settle before freezing this abstract

- [ ] Is the primary claim the *model* (contribution 3) or the *ESS result*
      (contribution 4)? The title and the first sentence must match whichever it is.
      If ESS turns out stronger, switch to title option 3 — but decide by week 10,
      not week 14.
- [ ] Target venue (IEEE Access / IJHPCA / The Visual Computer) — changes the
      length budget and the framing (systems vs graphics).
- [ ] Do we include the VR/Quest 3 material at all in the paper, or keep it for the
      EL presentation only? Recommendation: keep it out of the paper; it invites
      comparisons to VRSplat that we do not want.
