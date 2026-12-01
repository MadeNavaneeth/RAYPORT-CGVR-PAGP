# Effort measurement protocol

This is the instrument behind contribution #2. It has to be **specified before
the first line of code**, because effort cannot be reconstructed afterwards — and
because a reviewer will ask "who measured the hours, and how?".

## 0. Prior art we are extending, not repeating

Memeti et al. (2017, arXiv:1704.05316) measured productivity as *the percentage
of lines required to parallelise a code* with their tool **CodeStat**, on stencil
and SPEC/Rodinia benchmarks. We inherit that idea and extend it in three ways:

1. **Not satisficed with a single proxy.** Line count alone cannot tell you that
   OpenACC took two days and MPI took two weeks. We report **three** dimensions
   and refuse to collapse them into one score.
2. **A different kernel class.** A bandwidth-bound, data-dependent-branching
   graphics kernel, not a stencil. Whether the effort ordering transfers is
   itself a question.
3. **Modelled, not just tabulated.** The effort numbers feed the predictive model;
   they are not a standalone table.

Cite Memeti **in the first sentence** where effort is discussed. If our framing
reads as "we were first", the paper is dead on arrival with anyone who knows it.

## 1. Dimension A — Lines of code

**Tool-measured only.** Never counted by hand, never self-reported.

- Count **non-blank, non-comment** lines per backend, restricted to the backend's
  own source files (not shared headers — those are common cost and are reported
  separately as a constant).
- Use `cloc` or `tokei` if available; otherwise `analysis/effort.py` (included)
  which strips comments and blanks with the same rules.
- Record **added + modified** lines, not the final file length, so refactoring
  doesn't flatter a model.
- Report per backend: `total`, `kernel-only` (the actual compute inner loop), and
  `plumbing` (allocation, transfer, launch, error handling).

The `kernel-only` split is the interesting one: a directive-based model often
takes *fewest total lines but similar kernel lines*, which is a finding.

## 2. Dimension B — Distinct concepts

Line count cannot see that OpenACC requires the programmer to learn a compiler's
cost model privately. So publish a **closed list** of concepts and score each
backend against it (1 = must be understood to get a correct, non-trivial port).

The list is fixed at 20 items. **Do not add items mid-project** — that would make
earlier backends look cheap. If an item must be added, re-score *all* backends.

| # | Concept | CUDA | OpenACC | MPI | Numba | SIMD |
|---|---|---|---|---|---|---|
| 1 | explicit device memory allocation | ☐ | ☐ | ☐ | ☐ | ☐ |
| 2 | explicit host↔device data transfer | ☐ | ☐ | ☐ | ☐ | ☐ |
| 3 | kernel launch / grid-block configuration | ☐ | ☐ | ☐ | ☐ | ☐ |
| 4 | thread-index arithmetic | ☐ | ☐ | ☐ | ☐ | ☐ |
| 5 | shared / scratch memory management | ☐ | ☐ | ☐ | ☐ | ☐ |
| 6 | explicit synchronisation | ☐ | ☐ | ☐ | ☐ | ☐ |
| 7 | atomics / race handling | ☐ | ☐ | ☐ | ☐ | ☐ |
| 8 | occupancy or tile-size tuning | ☐ | ☐ | ☐ | ☐ | ☐ |
| 9 | divergence / predication awareness | ☐ | ☐ | ☐ | ☐ | ☐ |
| 10 | memory-coalescing awareness | ☐ | ☐ | ☐ | ☐ | ☐ |
| 11 | cache/texture-object semantics | ☐ | ☐ | ☐ | ☐ | ☐ |
| 12 | asynchronous streams / overlap | ☐ | ☐ | ☐ | ☐ | ☐ |
| 13 | error-handling convention of the model | ☐ | ☐ | ☐ | ☐ | ☐ |
| 14 | build system / compiler-flag knowledge | ☐ | ☐ | ☐ | ☐ | ☐ |
| 15 | debugging or profiling tool support | ☐ | ☐ | ☐ | ☐ | ☐ |
| 16 | data-layout directives / annotations | ☐ | ☐ | ☐ | ☐ | ☐ |
| 17 | domain decomposition across ranks/nodes | ☐ | ☐ | ☐ | ☐ | ☐ |
| 18 | collective communication semantics | ☐ | ☐ | ☐ | ☐ | ☐ |
| 19 | JIT/compile-time specialisation handling | ☐ | ☐ | ☐ | ☐ | ☐ |
| 20 | runtime dispatch / portability abstraction | ☐ | ☐ | ☐ | ☐ | ☐ |

Fill this in **as you go**, dated, in `LOGBOOK.md`. Retrospective scoring is
guesswork and reviewers can tell.

## 3. Dimension C — Developer hours

The only honest source is **commit timestamps plus a logbook**.

Rules:
- Every work session starts with a commit or a `LOGBOOK.md` entry containing the
  timestamp; every session ends with one. Sessions spanning midnight are split.
- Hours are attributed **per backend, per person**, and summed.
- Log *blocked* hours separately from *productive* hours. A model that costs three
  days stuck on a compiler flag is a real cost, and hiding it would bias the
  result in favour of the models we already know.
- Learning time for a model counts **the first time it is used**, and is amortised
  to zero for later backends of the same model (state this explicitly).

## 4. Experiments — non-negotiable rigour

These are the things that make a performance number survive review.

1. **≥30 repetitions** per configuration; report **median and IQR**, never best-of-N.
2. **Lock clocks**: `nvidia-smi -lgc <freq>` before the matrix, restore after.
   Record the frequency used.
3. **Log thermals and clocks** at the start and end of every run. Discard and
   re-run any trial where the SM clock moved by more than 5%.
4. **Warm-up**: discard the first 10 iterations (shader/module loading, cache fill).
5. **Statistical test** for every pairwise claim (Mann–Whitney U is appropriate —
   timings are not normally distributed). Report the p-value.
6. **Cloud variance**: on Colab/Kaggle, repeat each configuration on ≥2 different
   sessions. Report the across-session spread, and treat cross-architecture
   comparisons as trends, not exact ratios.
7. **One command**: `python analysis/bench.py --matrix spec/run_matrix.json` must
   regenerate every number in the paper.
8. **Raw data**: `experiments/<run-id>/results.csv` + `manifest.json`, archived
   (Zenodo/OSF) before submission.

## 5. What we report

Per (backend × microarchitecture × ESS × volume × image size):

`ms_median, ms_iqr, MTPL_s, GB_s, pct_peak, occupancy, divergence, PSNR_vs_dense,
maxdiff_vs_dense, J_per_frame, LOC_total, LOC_kernel, concepts_hit, person_hours`

Then, and only then, the derived views:

- **effort vs efficiency** scatter (the "portability tax" curve),
- **Pennycook PP** and **Marowka portability efficiency** for each model,
- the **fitted model** and its held-out error.

## 6. Anti-gaming checklist

- [ ] Fixed starting state (same repo commit) for every backend?
- [ ] Same person, or same-skill pairing, across backends? (record who)
- [ ] No backend written after learning the results of another?
- [ ] Concept list frozen before scoring the first backend?
- [ ] Blocked hours reported, not omitted?
- [ ] Framework/library code excluded from LOC counts, consistently?
- [ ] Shared-header LOC reported once, not per backend?
