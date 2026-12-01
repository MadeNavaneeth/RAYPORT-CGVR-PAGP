# LOGBOOK

The effort metric (dimension C) is only as good as this file. **Start it today.**
Hours cannot be reconstructed later, and a reviewer will ask how they were measured.

## Rules

- One block per work session. Timestamp in IST, ISO-8601.
- `backend`: which implementation the session was for (`cpu`, `cuda`, `openacc`,
  `mpi`, `numba`, `simd`, or `paper`/`infra`).
- Record **blocked** minutes separately from **productive** minutes. Time lost to
  a compiler flag is a real cost of a programming model and hiding it biases the
  result in favour of whatever we already knew.
- Learning time for a model counts the **first** time that model is used; later
  sessions with the same model are productive time only.
- Never edit a past block. Append a correction line instead.

## Format

```
### YYYY-MM-DDTHH:MM  ·  <person>  ·  <backend>
productive: <h:mm>   blocked: <h:mm>
did:      <one or two lines>
blocked-on: <what, if anything>
next:     <one line>
```

---

## Day 1 — 2026-11-18 · scaffold

### 2026-11-18T04:20 · Yuva T (scaffold session, logged by project setup)
productive: 0:30   blocked: 0:00
did:        read spec, built `raycast_cpu` + `raycast_cuda`, ran the equivalence gate
blocked-on: nothing
next:       implement octree ESS

### 2026-11-18T04:20 · Sanvi H S (scaffold session, logged by project setup)
productive: 0:30   blocked: 0:00
did:        generated the 128³/256³/512³ volume set, verified fill ratio is exact
blocked-on: nothing
next:       implement the distance-map path + `bench.py` experiment E2

### 2026-11-18T04:20 · Yadamreddy Navaneeth (scaffold session, logged by project setup)
productive: 0:30   blocked: 0:00
did:        ran `bench.py` E1_smoke, inspected manifest, drafted the abstract
blocked-on: nothing
next:       OpenGL display of the PPM output

> **NOTE — these three entries are placeholders written at scaffold time.** Replace
> them with your own real sessions, or the effort data is worthless. The honest
> version of this file, kept from today, is worth more than a perfect version
> reconstructed in week 12.

---

## Decisions log

| Date | Decision | Evidence |
|---|---|---|
| 2026-11-18 | `spec/kernel_spec.md` frozen | agreed by all three |
| 2026-11-18 | Equivalence tolerance set to 1 LSB | CPU vs CUDA measured max diff = 1, PSNR 87.4–88.9 dB |
| 2026-11-18 | ESS must report quality against dense | naive brick ESS reached only 37.9 dB |
| 2026-11-18 | Shared header is for cpu+cuda only | effort metric would otherwise measure wiring, not expression |
| 2026-11-18 | **Kernel changed pre-freeze: phase-aligned skip** | F4 — jumping to `exit+dt/2` re-phases the march; alignment is what makes ESS exact |
| 2026-11-18 | **Kernel changed pre-freeze: occupancy dilated ≥1 voxel** | F4 — needed for exactness alongside phase alignment; costs ~19% of skip benefit |
| 2026-11-18 | ESS exactness is now a hard requirement for every remaining rung | spec §3; octree and distance maps must both comply |
| 2026-11-18 | **Timing harness fixed: binaries now emit every rep (`ms_all`) plus `--warmup`, and `bench.py` owns median/IQR** | the binaries previously reported only the last rep, which silently violated the ≥30-rep / median+IQR rule the spec demands. A protocol the code does not implement is not a protocol |

## Open questions

- [ ] Why is brick ESS slower than dense on CUDA at 256²? Divergence, or simply
      not bandwidth-bound yet? Answer with `ncu` in E2, and at 1024² where it should flip.
- [ ] Does the fill-ratio → ESS-speedup curve have a knee? (E2 sweeps 0.05/0.15/0.30/0.60.)
- [ ] Is the 1-LSB tolerance stable at 1024² and 512³, or does it grow with accumulator length?
- [ ] 210 MHz idle clock reported in the manifest — lock clocks before any run that
      goes into the paper (`nvidia-smi -lgc <freq>`).
