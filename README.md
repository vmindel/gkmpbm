# `gkmpbm` — General-Alphabet Thermodynamic PBM Modeling & de Bruijn Array Design

Self-contained, GPU-first PyTorch package (CUDA, with optional Triton kernels; the same code runs on CPU in pure PyTorch, which is also what runs on Apple Silicon) for:

1. **Thermodynamic universal PBM inference (`OccupancyGkmModel`)** — pairs two-state Langmuir binding and a learned 5'→3' glass-to-solution steric accessibility curve (*Bayer, O'Hagan, Miodownik & Afek, NAR 2025, Eq. 6–7*) with non-additive gapped $k$-mer free energies ($v = S_{\text{rc}} M^\top w$), collapsing to a single $q^l$ lookup table.
2. **Native multi-letter epigenetics (`q=4` DNA, `q=6` 5mC, or any custom base-$q$ alphabet)** — models strand-specific 5mC duplexes (`ACMWGT`), `6mA`, `5mC + 5hmC`, DNA lesions, or mismatch arrays with exact double-stranded reverse-complement symmetry.
3. **Compact & hazard-repaired universal `Mod-uPBM` array design** — native base-6 Eulerian de Bruijn cycles eliminate the $GF(7^7) \to 6$ bloat (**14,734 probes** cover 100% of all $6^7$ methylated 7-mers, **3.19× smaller** than 47,061), and deficit-aware repair removes homopolymers ($\ge 4$) and internal hairpins ($\ge 6$ bp stem) to **0.00%** — judged on the alphabet symbols by default, or on the chemical bases of the synthesised strand (`M` is a cytosine, `W` is a guanine) with `hazard_identity="chemical"`. The audit reports both.
4. **Pilot-to-Focused array design for BOTH 4-letter DNA and 6-letter `5mC` (`design_focused_pbm_probes`)** — exact flat $q^{l-1}$ de Bruijn forward-backward KL-Boltzmann sampling focuses probe density around a pilot TF's active motifs and flanking variants without collapsing into tandem repeats.

> **Read next:** [TECHNICAL.md](TECHNICAL.md) explains every algorithm and design choice in plain English. [docs/HAZARDS.md](docs/HAZARDS.md) explains the synthesis/hairpin rules, the symbol-versus-chemical switch and what each choice costs. [CHANGELOG.md](CHANGELOG.md) lists what changed in 0.2.0, including the changes that alter results. [What to expect on real data](#what-to-expect-on-real-data) gives held-out accuracy on the real ETS1 and EGR1 arrays. [docs/afek_pbm_5page_walkthrough.pdf](docs/afek_pbm_5page_walkthrough.pdf) shows full benchmark figures on `GSE299470`–`GSE299472` (`ETS1` & `EGR1`).

---

## Install (30 seconds)

Requires Python `>= 3.10`, `numpy`, `pandas`, `scipy`, and `torch` (`triton` installs automatically on Linux x86_64; without it, or without a GPU, everything runs in pure PyTorch).

```bash
# Install directly from GitHub:
pip install git+https://github.com/vmindel/gkmpbm.git

# Or clone for editable development, examples, and tests:
git clone https://github.com/vmindel/gkmpbm.git
cd gkmpbm
pip install -e ".[dev]"
pytest -q
```

---

## Understanding the 6-Letter Double-Stranded `5mC` Alphabet (`ACMWGT`)

Standard 4-letter DNA cannot distinguish cytosine (`C`) from 5-methylcytosine (`5mC`) — and in a **double-stranded** array, a `G` sitting *opposite* a `5mC` is chemically different from a `G` opposite an unmethylated `C`!

`gkmpbm` encodes double-stranded 5mC DNA with `MOD_5MC_ALPHABET = "ACMWGT"` and reverse-complement involution `MOD_5MC_COMP = (5, 4, 3, 2, 1, 0)`:

```text
Index:     0   1   2   3   4   5
Symbol:    A   C   M   W   G   T
Pairs:     T   G   W   M   C   A    (A <-> T,  C <-> G,  M <-> W)
```

* **`M`** = 5-methylcytosine (`5mC`) on the read strand.
* **`W`** = Guanine (`G`) on the read strand whose partner on the opposite strand is `5mC`.

| CpG dinucleotide (top strand) | Bottom strand (5'→3') | Physical duplex state |
|---|---|---|
| `CG` | `CG` | Unmethylated (symmetric palindrome) |
| `MG` | `CW` | **Hemi-methylated** (top strand `5mC` only) |
| `CW` | `MG` | **Hemi-methylated** (bottom strand `5mC` only) |
| `MW` | `MW` | **Symmetrically methylated** (both strands `5mC`) |

Why this matters biologically: for an asymmetric motif like `ETS1` (`CTTCCG`), **`CTTCMG`** (top-strand `5mC`) enhances binding while **`CTTCCW`** (bottom-strand `5mC`) and **`CTTCMW`** (symmetric `5mC`) abolish it — and `OccupancyGkmModel` separates all three states automatically because `RC("CTTCMG") == "CWGAAG"`, `RC("CTTCCW") == "MGGAAG"`, and `RC("CTTCMW") == "MWGAAG"`.

---

## Copy-Paste Recipes

### Recipe 1: Fit 4-Letter `Ex-uPBM` & Score Distal Flanks / Mutants

```python
import pandas as pd
from gkmpbm import DNA4_ALPHABET, DNA4_COMP, OccupancyGkmModel, compute_ds_kmer_medians

df = pd.read_csv("GSM9039581_to_DNADataset_ETS1.csv.gz")
seqs = df["seq"].str.slice(0, 42).tolist()   # trim 18-bp constant 3' primer
y = df["y"].to_numpy(dtype="float32")

model = OccupancyGkmModel(q=4, l=11, k=7)    # fast 2-bit DNA path
info = model.fit(seqs, y, lam=200.0, n_steps=320)   # y may be in any units (raw counts, log, z-scores)
print(f"train r = {info['train_r']:.3f}, fit in {info['fit_sec']:.1f}s")
model.save("ets1_ex_upbm.pt")

# Inspect top canonical 11-mers (with site occupancy & single-site predicted intensity)
print(model.top_lmers(15).to_string(index=False))

# Learned 5' (solution) -> 3' (glass/primer) steric profile (mean = 1.0)
alpha = model.alpha_pos.cpu().numpy()
print(f"Steric curve: 5'={alpha[0]:.2f} -> mid={alpha[len(alpha)//2]:.2f} -> 3'={alpha[-1]:.2f}")

# Score distal 3' flanking 8-mers (exact marginalization over all alignments & backgrounds)
flanks = [f"TTCCGG{a}{b}" for a in DNA4_ALPHABET for b in DNA4_ALPHABET]
pred_flanks = model.score_short_motifs(flanks)
_, emp_med, emp_cnt = compute_ds_kmer_medians(
    seqs, y, k=8, alphabet=DNA4_ALPHABET, comp=DNA4_COMP, target_kmers=flanks
)
```

Things worth knowing when fitting:

* **Units of `y` do not matter.** `fit` standardises the response internally and stores `c0`, `c1` in your units, so `lam` means the same thing for raw counts and for log-intensities (`standardize_y=False` restores the old behaviour). Whether to log-transform is still your decision.
* **Inputs** can be strings, or integer arrays/tensors of digit codes in alphabet order (`0,1,2,3 = A,C,G,T`).
* **`score_short_motifs` is exact** (all alignments × all flanks, no sampling) and is on the model's *single-site* scale: `c0` plus the contribution of one site. `c0` is the intercept at zero occupancy, which lies below the intensity of a real background probe, so compare these scores with empirical medians by rank or correlation, not by absolute level.
* **Template set.** `basis_mode` accepts `"gkm"`, `"left_anchored"` and `"full_span"` on both alphabets. The default `"span_anchored"` keeps its historical meaning, which differs between the DNA path (`left_anchored`) and the base-$q$ path (`full_span`); see [TECHNICAL.md](TECHNICAL.md).
* **Reproducibility.** CPU fits are bit-reproducible. Repeated GPU fits are not bit-identical (parallel sums are accumulated in a different order on every run) but agree to 0.003% of the response standard deviation or better in every setting tested, and with the CPU result to four decimals of held-out correlation.

---

### Recipe 2: Fit 6-Letter `Mod-uPBM` (`ACMWGT`), Inspect Top Methylated 8-mers & Score Mixed-Length Motifs

```python
import pandas as pd
from gkmpbm import (
    MOD_5MC_ALPHABET,
    MOD_5MC_COMP,
    OccupancyGkmModel,
    QaryPrimalGkmModel,
    compute_ds_kmer_medians,
)

df = pd.read_csv("GSM9039575_to_DNADataset_ETS1.csv.gz")
seqs = df["seq"].str.slice(3, 28).tolist()   # strip 3-bp 5' and 3' GCG clamps -> 25 bp
y = df["y"].to_numpy(dtype="float32")

# Fast linear baseline (~0.02 s/fold on GPU):
lin = QaryPrimalGkmModel(alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, l=8, k=5)
lin.fit_ridge(seqs, y, lam=300.0)

# Thermodynamic Langmuir + steric model (~1 s on GPU):
occ = OccupancyGkmModel(alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, l=8, k=5)
occ.fit(seqs, y, lam=150.0, n_steps=260)
occ.save("ets1_mod_upbm.pt")

# Top canonical methylated 8-mers directly from the collapsed 6^8 table
print(occ.top_lmers(15).to_string(index=False))

# Mixed-length scoring works in a single call (6-mers AND unseen 9-mers!)
motifs = ["MTTCMG", "CTTCMG", "CTTCCG", "CTTCCW", "CTTCMW", "ACTTCMGGT", "ACTTCCWGT"]
scores = occ.score_short_motifs(motifs)
for m, s in zip(motifs, scores):
    print(f"  {m:10s}  pred={s:+.3f}")

# Compare 6-mers against exact probe-deduplicated empirical double-stranded medians
core6 = ["MTTCMG", "CTTCMG", "CTTCCG", "CTTCCW", "CTTCMW"]
_, emp_med, emp_cnt = compute_ds_kmer_medians(
    seqs, y, k=6, alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, target_kmers=core6
)
```

---

### Recipe 3: Design a Compact 1× Native Base-6 Universal `Mod-uPBM` (3.19× Smaller Than `GF(7^7) → 6`)

```python
from gkmpbm import (
    MOD_5MC_ALPHABET,
    MOD_5MC_COMP,
    audit_pbm_probes,
    generate_qary_eulerian_debruijn,
    slice_debruijn_to_probes,
)

# Exact Eulerian cycle visiting all 6^7 = 279,936 methylated 7-mers exactly once
cyc = generate_qary_eulerian_debruijn(q=6, order=7, seed=42)
probes_15k = slice_debruijn_to_probes(
    cyc, order=7, var_len=25, alphabet=MOD_5MC_ALPHABET, clamp_5p="GCG", clamp_3p="GCG"
)
print(f"Generated {len(probes_15k):,} probes")   # 14,734 probes!
print(audit_pbm_probes(probes_15k, alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, var_start=3, var_end=28))
```

---

### Recipe 4: Design a Hazard-Repaired 6-Letter `Mod-uPBM` for Any Chip Budget (Symbol or Chemical Rule)

```python
from gkmpbm import MOD_5MC_ALPHABET, MOD_5MC_COMP, design_constrained_mod_upbm_probes

# Packs independently seeded base-6 Eulerian cycles up to n_probes and repairs:
#   - homopolymers > max_homopolymer (3 bans runs of 4 or more)
#   - internal reverse-complement stems >= stem_len with loop >= min_loop (blocks self-hairpins)
# hazard_identity decides what "the same base" means:
#   "symbol"   (default) runs and stems of the six symbols; GWGW is not a run
#   "chemical" runs and stems of the chemical bases on the synthesised strand
#              (M is a cytosine, W is a guanine): GWGW is four guanines
probes_safe, report = design_constrained_mod_upbm_probes(
    n_probes=47061,
    var_len=25,
    order=7,
    alphabet=MOD_5MC_ALPHABET,
    comp=MOD_5MC_COMP,
    max_homopolymer=3,
    stem_len=6,
    min_loop=3,
    clamp_5p="GCG",
    clamp_3p="GCG",
    hazard_identity="chemical",
    return_report=True,          # audit of the finished array (same keys as audit_pbm_probes)
    seed=42,
)
print(f"symbol-level hazards:   {100 * report['symbol_any_violation_rate']:.2f}% of probes")
print(f"chemical-level hazards: {100 * report['chem_any_violation_rate']:.2f}% of probes "
      f"(G-runs: {100 * report['chem_G_run_ge4_rate']:.2f}%)")
print(f"designable 6-mers covered: {100 * report['k6_chem_valid_coverage_frac']:.2f}% "
      f"(min count {report['k6_chem_valid_nonpal_min']}); "
      f"designable 7-mers on no probe: {report['k7_chem_valid_uncovered_nonpal']:,}")
```

Measured on this exact call (47,061 probes): with `hazard_identity="symbol"` the array has 0.00% symbol-level hazards but 35.0% of probes still carry a chemical-level one (17.8% have a guanine run of four or more, 8.9% a 6-bp stem). With `hazard_identity="chemical"` both levels are 0.00%, every designable 6-mer is still on at least 24 probes, and the price is that sites with four consecutive guanines or cytosines (in any methylation state) can no longer be on the array: 6.4% of 7-mers. [docs/HAZARDS.md](docs/HAZARDS.md) has the full comparison so you can choose.

---

### Recipe 5: Design Pilot-to-Focused Arrays (Both 4-Letter DNA & 6-Letter `5mC`!)

```python
from gkmpbm import OccupancyGkmModel, design_focused_pbm_probes

# (a) 4-letter DNA focused array (e.g. 10K chip sampling flanking & mutant variants deeply)
dna_pilot = OccupancyGkmModel.load("ets1_ex_upbm.pt")
focused_dna, cal_dna = design_focused_pbm_probes(
    dna_pilot,
    n_probes=10_000,
    var_len=36,
    target_excess_kl_nats=5.0,     # 0=uniform, 3-6=motif + diverse flanks, 12+=tight lock
    target_gc=0.50,                # GC targeting is available for 4-letter DNA only
    max_homopolymer=4,
    forbidden_patterns=["GTCTTGAT", "CGCTTGAC"],   # optional primer/RE seeds (+ RC)
    primer_3p="GTCTTGATTCGCTTGACGCTGCTG",          # runs/patterns across this junction are excluded too
    seed=42,
)
assert cal_dna["reached_target"]   # False (with a warning) if the KL target is beyond what the table allows

# (b) 6-letter 5mC focused array (native base-6 flat de Bruijn KL-Boltzmann sampling!)
mod_pilot = OccupancyGkmModel.load("ets1_mod_upbm.pt")
focused_mod, cal_mod = design_focused_pbm_probes(
    mod_pilot,
    n_probes=10_000,
    var_len=25,
    target_excess_kl_nats=4.0,
    max_homopolymer=3,             # bans runs of 4 or more ...
    hazard_identity="chemical",    # ... of chemical bases (default "symbol": of the 6 symbols)
    clamp_5p="GCG",
    clamp_3p="GCG",
    seed=42,
)
```

Focused design makes runs and forbidden patterns impossible by construction, inside the variable region and across its junctions with the clamps and primer. It does **not** constrain hairpin stems: run `audit_pbm_probes` on the result.

---

### Recipe 6: Define Any Custom Modified-Base or Mismatch Alphabet

Every base-$q$ function accepts `(alphabet, comp)` where `comp` is a reverse-complement involution (`comp[comp[i]] == i`):

```python
from gkmpbm import OccupancyGkmModel, audit_pbm_probes, generate_qary_eulerian_debruijn, slice_debruijn_to_probes

# Example A: 6mA double-stranded (Y = 6mA, Z = T opposite 6mA)
ALPHA_6MA = "ACGTYZ"
COMP_6MA  = (3, 2, 1, 0, 5, 4)        # A<->T, C<->G, Y<->Z

# Example B: 5mC + 5hmC simultaneously (8-letter: M/W for 5mC, H/J for 5hmC)
ALPHA_8   = "ACMHJWGT"
COMP_8    = (7, 6, 5, 4, 3, 2, 1, 0)  # A<->T, C<->G, M<->W, H<->J

# q is inferred automatically from len(alphabet); comp is validated as an involution!
model_6ma = OccupancyGkmModel(alphabet=ALPHA_6MA, comp=COMP_6MA, l=8, k=5)

# Single-stranded arrays (no reverse-complement averaging):
ss_model = OccupancyGkmModel(alphabet=ALPHA_6MA, comp=COMP_6MA, l=8, k=5, rc_symmetric=False)

# Generate a universal 6mA order-7 array directly on base 6:
cyc_6ma = generate_qary_eulerian_debruijn(q=6, order=7, seed=42)
probes_6ma = slice_debruijn_to_probes(cyc_6ma, order=7, var_len=25, alphabet=ALPHA_6MA)
audit_pbm_probes(probes_6ma, alphabet=ALPHA_6MA, comp=COMP_6MA, var_start=3, var_end=28)

# For a custom alphabet, say which chemical base each symbol is to get the chemical-level
# hazard report (and to use hazard_identity="chemical" in the designers):
audit_pbm_probes(probes_6ma, alphabet=ALPHA_6MA, comp=COMP_6MA, var_start=3, var_end=28,
                 chem_map="ACGTAT")          # Y (6mA) is an adenine, Z is a thymine
# For the 8-letter alphabet above: chem_map="ACCCGGGT"
```

---

## Command-Line Interface (`gkmpbm`)

```bash
# Compact 1x native base-6 Eulerian universal array (14,734 probes)
gkmpbm design-universal --mode eulerian --alphabet ACMWGT --order 7 --var-len 25 --out mod_15k.csv

# Hazard-repaired 47K Mod-uPBM array: 0% runs and hairpins at the symbol level (default) ...
gkmpbm design-universal --mode constrained --alphabet ACMWGT --n-probes 47061 --out mod_47k_safe.csv
# ... or on the chemical bases of the synthesised strand
gkmpbm design-universal --mode constrained --alphabet ACMWGT --n-probes 47061 \
    --hazard-identity chemical --out mod_47k_chem.csv

# Audit any existing probe CSV or TXT (always reports symbol-level AND chemical-level hazards)
gkmpbm audit --input mod_47k_safe.csv --alphabet ACMWGT --var-start 3 --var-end 28 --kmer-sizes 6,7

# Fit 4-letter Ex-uPBM & print top 15 11-mers
gkmpbm fit --csv GSM9039581_to_DNADataset_ETS1.csv.gz --trim-3p 18 --l 11 --k 7 --top-lmers 15 --save-model ets1.pt

# Fit 6-letter 5mC Mod-uPBM & score motifs
gkmpbm fit --csv GSM9039575_to_DNADataset_ETS1.csv.gz --trim-5p 3 --trim-3p 3 \
    --alphabet ACMWGT --l 8 --k 5 --top-lmers 15 --save-model ets1_mod.pt

# Generate 10K focused DNA OR 5mC probes (auto-selects max-homopolymer=4 for q=4, 3 for q=6)
gkmpbm design-focused --model ets1.pt     --n-probes 10000 --var-len 36 --kl-nats 5.0 --out focused_dna.csv
gkmpbm design-focused --model ets1_mod.pt --n-probes 10000 --var-len 25 --kl-nats 4.0 --clamp-5p GCG --clamp-3p GCG \
    --hazard-identity chemical --out focused_mod.csv
```

Useful flags: `fit --basis-mode {gkm,left_anchored,full_span}`, `fit --no-standardize-y`, `fit --lam` (default 200 for the occupancy model, 10,000 for `--linear`; the two penalties are on different scales), `design-universal --max-repair-iters`, `--chem-map` for custom alphabets. Run any subcommand with `--help`.

---

## Runnable Examples

```bash
python examples/01_fit_ex_upbm_and_flanks.py --demo
python examples/02_fit_mod_upbm_5mc.py --demo
python examples/03_design_custom_pbm_arrays.py --demo
```

Each script also supports `--csv path/to/data.csv.gz` (run with `--help` for all flags).

---

## What to Expect on Real Data

The `--demo` runs above use synthetic probes with a planted motif and reach held-out correlations of 0.93–0.97. Real arrays are noisier. Recipes 1 and 2, run unchanged on the Afek *et al.* ETS1 and EGR1 arrays (`GSE299470`–`GSE299472`) with a random 80/20 split of the probes, give:

| Array | Probes | Model `(q, l, k)` | Held-out Pearson r | Held-out Spearman | Linear ridge baseline (Pearson) |
|---|---:|---|---:|---:|---:|
| ETS1 `Ex-uPBM` (`GSM9039581`) | 412,710 | `(4, 11, 7)` | 0.645 | 0.29 | – |
| EGR1 `Ex-uPBM` (`GSM9039582`) | 412,710 | `(4, 11, 7)` | 0.785 | 0.55 | – |
| ETS1 `Mod-uPBM` (`GSM9039575`) | 47,061 | `(6, 8, 5)` | 0.156 | 0.16 | 0.142 |
| EGR1 `Mod-uPBM` (`GSM9039576`) | 47,061 | `(6, 8, 5)` | 0.637 | 0.66 | 0.597 |

How to read this:

* **These are probe-level correlations over all probes**, most of which carry no binding site. Comparisons at the level of k-mer medians (as in the walkthrough PDF) are a different measure; they were not re-run for this release, and the PDF's figures were produced before it.
* **The ETS1 5mC array is weak for every model tried**, linear and thermodynamic alike. Treat scores from a model fitted on it with caution.
* **The response in these files is z-scored but strongly right-skewed** (the brightest ETS1 probe lies 92 standard deviations above the mean), so a few bright probes dominate both the fit and Pearson's r. A log or asinh transform before fitting may suit such data better; that has not been evaluated here.
* **Units do not matter.** Rescaling the same response to `1000·y + 500` leaves all four results unchanged; version 0.1.0 dropped from 0.644 to 0.250 (ETS1) and from 0.785 to 0.425 (EGR1) on the `Ex-uPBM` arrays. At the file's own units 0.1.0 and 0.2.0 agree on the `Ex-uPBM` arrays, and 0.2.0 is slightly better on the 5mC arrays (0.637 against 0.620 for EGR1).
* **Fit time** on an NVIDIA A40: 3.5–5.9 s for the 412,710-probe arrays, about 1 s for the 5mC arrays.

---

## Practical `(q, l, k)` Sizing Guide

| Regime | Recommended `(q, l, k)` | Lookup table $q^l$ | A40 GPU fit | 4 CPU threads |
|---|---|---:|---:|---:|
| `Ex-uPBM` (`PBM10` 37K – `PBM12` 932K) | `(4, 11, 7)` | `4,194,304` | 4–6 s (32K to 412K probes) | 80–115 s at 32K probes |
| Small `Ex-uPBM` (`PBM9` 9K) | `(4, 9, 6)` or `(4, 11, 7)` | `262K`–`4.2M` | ~1–5 s | 5 s at `(4, 9, 6)` |
| Larger window | `(4, 12, 8)` | `16,777,216` | 19 s at 32K probes, 1.2 GiB | not measured |
| `5mC Mod-uPBM` (15K–47K) | `(6, 8, 5)` | `1,679,616` | 0.9 s at 4.8K probes | 8 s |
| Custom 8-letter (`5mC + 5hmC`) | `(8, 7, 4)` or `(8, 6, 4)` | `262K`–`2.1M` | not measured | not measured |

> Timings are for 320 optimiser steps (260 for 5mC), on synthetic 36-bp (DNA) and 25-bp (5mC) probes and on the real 412K-probe arrays above; the 932K-probe and 8-letter regimes have not been timed with this version. Keep `l <= 8` for `q = 6` (`6^9 = 10.1M`) and `l <= 7` for `q = 8` (`8^8 = 16.8M`) to stay fast and memory-light on single GPUs or laptops.
