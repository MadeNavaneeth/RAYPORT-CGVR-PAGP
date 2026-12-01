# Running RayPort on Colab / Kaggle (T4 · P100)

Why this matters: the paper's design has **three microarchitectures** as an axis, and
only one of them (Ampere, the laptop) has been exercised. Two of the paper's central
results — F11 (the concurrency ceiling) and F12 (realisation tracks the roofline) —
rest on a single GPU. A reviewer will ask whether they are properties of GPU volume
rendering or of an RTX 3070 Ti Laptop. **This is the run that answers it.**

⚠️ **Honest status:** `tools/build_linux.sh` was written on Windows and has **never
been executed on Linux** — this machine has no usable Linux environment. The sources
should be portable (see the script header) but "should" is not "compiled". Treat step 3
as the first thing you validate, not the last.

---

## 1. Get the code onto the machine

Colab has no GPU-less path to your disk, so pick one:

- **Google Drive** (simplest): upload the `rayport/` folder to Drive, then
  ```python
  from google.colab import drive; drive.mount('/content/drive')
  %cd /content/drive/MyDrive/rayport
  ```
- **GitHub**: push the repo, then `!git clone <url> && cd rayport`
- **Zip**: `!unzip -q rayport.zip -d /content` then `%cd /content/rayport`

For Kaggle, the same three options work; the dataset upload path is the least fragile.

## 2. Check you actually have the GPU you think you have

```python
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
```
Colab's free tier is usually a **T4 (sm_75, 16 GB)**. Kaggle offers **T4 ×2** or
**P100 (sm_60, 16 GB)** — the P100 is Pascal, so it is a genuinely different design
point (HBM2, no tensor cores, weak FP16). Either is useful; record which you got.

## 3. Build — and do not proceed until it says BUILD OK

```python
!bash tools/build_linux.sh
```
The script compiles for the **local** architecture (`-arch=native`) and prints the
binary's own device self-report at the end. **Read that line.** If it names the wrong
GPU, every number you produce is invalid.

If the build fails, fix the script rather than hand-compiling — the whole point is that
the same tree builds on all three machines.

## 4. Generate the volumes

```python
!python data/procgen/gen_volume.py --n 128 --kind spheres --fill 0.15 --seed 1 --out data/vol/s128_f015.vol
!python data/procgen/gen_volume.py --n 256 --kind spheres --fill 0.15 --seed 1 --out data/vol/s256_f015.vol
!python data/procgen/gen_volume.py --n 512 --kind spheres --fill 0.15 --seed 1 --out data/vol/s512_f015.vol
```
Volumes are seeded, so they are byte-identical to the laptop's — that is what makes the
cross-device comparison valid.

## 5. Run the two experiments that matter for the generalisation test

```python
!python analysis/bench.py --exp E8_mlp  --reps 30
!python analysis/bench.py --exp E9_realised_vs_op --reps 30
```
Both are cheap (minutes). `E8_mlp` gives the concurrency curve; `E9_realised_vs_op`
gives realisation against operating point. If you have time budget left, add
`!python analysis/bench.py --exp E6_exact --reps 30` to confirm exactness also holds
on a different microarchitecture — a useful secondary result.

**Expected wall-clock:** E8 ≈ 1–2 min, E9 ≈ 3–5 min on a T4. If it is far slower, the
build probably targeted the wrong architecture.

## 6. Bring the results back

```python
!zip -r rayport_runs_$(date +%Y%m%d).zip experiments/
from google.colab import files; files.download(f'rayport_runs_....zip')
```
Copy the `experiments/` directory into the laptop's `rayport/experiments/`, then:

```bat
python analysis\model.py
```

`model.py` scans every run it can find, pairs each ESS row with its dense baseline,
computes the realised fraction against `pct_peak`, and fits
`realised = a · pct_peak + b`. With one device it refuses to over-claim and says so;
with two it reports the cross-architecture fit and per-device residuals.

---

## What a good outcome looks like

| Outcome | Interpretation | What to do |
|---|---|---|
| T4 points land on the 3070 Ti's line (similar `a`) | Realisation–roofline is a property of the kernel class | Promote F12 to a general claim; it becomes contribution #3 |
| T4 sits systematically above/below | The relationship is device-dependent | Report per-device fits; narrow the claim to Ampere and say so |
| T4's %peak never exceeds ~50% | T4 is latency-bound on this kernel too | You cannot test F12 there — say so, and use the E8 sweep to find T4's own knee |

All three are publishable. Only *not* running it is not publishable, because the paper's
three-architecture axis would then be a claim with one data point behind two of them.

## Traps

1. **Session GPU changes.** Colab can hand you a different GPU on reconnect. Record
   `nvidia-smi` output into the manifest (the harness already does) and check the device
   name in `experiments/*/manifest.json` before merging runs.
2. **Shared VMs.** Neighbours move the memory clock. The spec requires ≥5 reps across
   ≥2 sessions for cloud runs — do that, and report the spread, not the best.
3. **Do not compare absolute ms across devices.** Only `%peak`, `realised` and
   `lookups` travel; a T4's absolute millisecond figure is not comparable to a laptop's.
4. **Do not merge runs from different code versions.** Check `git` in the manifest. A
   merge across commits silently mixes algorithms.
