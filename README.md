# `gkmpbm` — General-Alphabet Thermodynamic PBM Modeling & de Bruijn Array Design

Self-contained, GPU-first PyTorch package (CUDA, with optional Triton kernels; the same code runs on CPU in pure PyTorch, including on Apple Silicon) for:

1. **Thermodynamic universal PBM inference (`OccupancyGkmModel`)** — pairs two-state Langmuir binding and a learned 5'→3' glass-to-solution steric accessibility curve (*Bayer, O'Hagan, Miodownik & Afek, NAR 2025, Eq. 6–7*) with non-additive gapped $k$-mer free energies ($v = S_{\text{rc}} M^\top w$), collapsing to a single $q^l$ lookup table.
2. **Native multi-letter epigenetics (`q=4` DNA, `q=6` 5mC, or any custom base-$q$ alphabet)** — models strand-specific 5mC duplexes (`ACMWGT`), `6mA`, `5mC + 5hmC`, DNA lesions, or mismatch arrays with exact double-stranded reverse-complement symmetry.
3. **Compact & hazard-repaired universal `Mod-uPBM` array design** — standard LFSR generators require prime-power alphabets ($q = 4, 7, \dots$), so 6-letter `Mod-uPBM` arrays previously stepped up to $GF(7^7)$ (47,061 probes). Native base-6 Eulerian de Bruijn cycles cover 100% of all $6^7$ methylated 7-mers directly in **14,734 probes** (3.19× fewer features, fitting an Agilent `8×15K` chamber), and deficit-aware repair removes homopolymers ($\ge 4$) and internal hairpins ($\ge 6$ bp stem) to **0.00%** — evaluated either on the alphabet symbols (default) or on the chemical bases of the synthesised strand (`M` as cytosine, `W` as guanine) via `hazard_identity="chemical"`. The audit reports both.
4. **Pilot-to-Focused array design for both 4-letter DNA and 6-letter `5mC` (`design_focused_pbm_probes`)** — exact flat $q^{l-1}$ de Bruijn forward-backward KL-Boltzmann sampling concentrates probe density around a pilot TF's active motifs and flanking variants without collapsing into tandem repeats.
5. **The last mile around the experiment (new in 0.3)** — held-out validation and penalty selection in one call (`fit_cv`, `gkmpbm fit --val-frac 0.2`); exact chemical G+C and methylation-density targets in focused design on any modified alphabet; order-ready chip assembly with replicates and controls plus vendor export (`assemble_chip`, `export_order`); GenePix `.gpr` / Agilent Feature Extraction readers with slide normalization (`read_scan`, `normalize_pbm_slide`); and interpretation figures (`ism`, `modification_scan`, energy logos, a fit-diagnostics panel).

> **Read next:** [TECHNICAL.md](TECHNICAL.md) explains the algorithms and modeling choices in plain English. [docs/HAZARDS.md](docs/HAZARDS.md) documents the synthesis and hairpin rules, the symbol-versus-chemical option, and measured trade-offs. [CHANGELOG.md](CHANGELOG.md) records release notes and version history. [What to expect on real data](#what-to-expect-on-real-data) summarizes held-out probe-level metrics on the ETS1 and EGR1 arrays. [docs/afek_pbm_5page_walkthrough.pdf](docs/afek_pbm_5page_walkthrough.pdf) presents full benchmark figures on `GSE299470`–`GSE299472` (`ETS1` & `EGR1`).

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

Figures (`plot_*`, `gkmpbm fit --diagnostics-plot`, `gkmpbm ism --plot/--logo`) additionally need matplotlib: install the `plot` extra (`pip install -e ".[plot]"`) or simply `pip install matplotlib`. Nothing else imports it.

---

## Understanding the 6-Letter Double-Stranded `5mC` Alphabet (`ACMWGT`)

Standard 4-letter DNA does not distinguish cytosine (`C`) from 5-methylcytosine (`5mC`), and in a **double-stranded** array a `G` sitting opposite a `5mC` is chemically distinct from a `G` opposite an unmethylated `C`.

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

Why this matters biologically: for an asymmetric motif like `ETS1` (`CTTCCG`), **`CTTCMG`** (top-strand `5mC`) enhances binding while **`CTTCCW`** (bottom-strand `5mC`) and **`CTTCMW`** (symmetric `5mC`) abolish it. `OccupancyGkmModel` resolves all three states directly because `RC("CTTCMG") == "CWGAAG"`, `RC("CTTCCW") == "MGGAAG"`, and `RC("CTTCMW") == "MWGAAG"`.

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
info = model.fit(seqs, y, lam=200.0, n_steps=320)   # standardized internally; c0, c1 stored in input units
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

Helpful notes when fitting:

* **Scale-invariant fitting.** `fit` standardises the response internally and rescales `c0` and `c1` back to your input units, so `lam=200` has consistent strength across raw fluorescence counts, log-intensities, and z-scores (`standardize_y=False` opts out).
* **Optional response transforms.** For heavy-tailed fluorescence distributions or extreme bright spots, `fit` also accepts `y_transform` (`"asinh"`, `"shifted_log"`, `"log1p"`, `"log"`, `"log2"`, `"sqrt"`, `"rank_normal"`, default `"none"`), `y_clip_quantiles` (e.g. `(0.0, 0.999)`), and `asinh_cofactor`. Transform parameters are saved inside the checkpoint; call `model.predict(seqs, inverse_transform=True)` to map predictions back to the original scale.
* **Inputs** may be strings, or integer arrays/tensors of digit codes in alphabet order (`0,1,2,3 = A,C,G,T`).
* **`score_short_motifs` is exact** (all alignments × all flanks, no sampling) on the model's *single-site* scale (`c0` plus the contribution of one site). Because `c0` represents zero occupancy across every window, it lies below typical background probe intensities; compare short-motif scores against empirical medians by rank, correlation, or relative differences.
* **Template set.** `basis_mode` accepts `"gkm"`, `"left_anchored"`, and `"full_span"` on both alphabets. The default `"span_anchored"` resolves to `"left_anchored"` on the 4-letter DNA path and `"full_span"` on the general base-$q$ path; pass an explicit name to match template sets across alphabets (see [TECHNICAL.md](TECHNICAL.md)).
* **Reproducibility.** CPU fits are bit-reproducible. Repeated GPU fits vary slightly due to parallel reduction order, agreeing within `<= 0.003%` of the response SD in our benchmarks (and matching CPU held-out correlation to four decimal places).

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

# Mixed-length scoring works in a single call (6-mers and unseen 9-mers)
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
print(f"Generated {len(probes_15k):,} probes")   # 14,734 probes (fits Agilent 8x15K)
print(audit_pbm_probes(probes_15k, alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, var_start=3, var_end=28))
```

---

### Recipe 4: Design a Hazard-Repaired 6-Letter `Mod-uPBM` for Any Chip Budget (Symbol or Chemical Rule)

```python
from gkmpbm import MOD_5MC_ALPHABET, MOD_5MC_COMP, design_constrained_mod_upbm_probes

# Packs independently seeded base-6 Eulerian cycles up to n_probes and repairs:
#   - homopolymers > max_homopolymer (3 bans runs of 4 or more)
#   - internal reverse-complement stems >= stem_len with loop >= min_loop (blocks self-hairpins)
# hazard_identity selects how "same base" and base pairing are defined:
#   "symbol"   (default) runs and stems over the six alphabet symbols; GWGW is not a run
#   "chemical" runs and stems over the chemical bases on the synthesised strand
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

On this 47,061-probe example (`seed=42`), `hazard_identity="symbol"` clears symbol-level hazards to `0.00%` while leaving `35.0%` of probes with a chemical-level run or stem (`17.8%` G-runs of length $\ge 4$, `8.9%` 6-bp stems). `hazard_identity="chemical"` clears both levels to `0.00%` across all five seeds tested (with or without a 24-bp 3' primer attached) while covering every chemically allowed 6-mer at least 24 times; the trade-off is excluding sites containing four consecutive guanines or cytosines in any methylation state (`6.4%` of 7-mers). See [docs/HAZARDS.md](docs/HAZARDS.md) for the full comparison.

---

### Recipe 5: Design Pilot-to-Focused Arrays (4-Letter DNA and 6-Letter `5mC`)

```python
from gkmpbm import OccupancyGkmModel, design_focused_pbm_probes

# (a) 4-letter DNA focused array (e.g. 10K chip sampling flanking & mutant variants deeply)
dna_pilot = OccupancyGkmModel.load("ets1_ex_upbm.pt")
focused_dna, cal_dna = design_focused_pbm_probes(
    dna_pilot,
    n_probes=10_000,
    var_len=36,
    target_excess_kl_nats=5.0,     # 0=uniform, 3-6=motif + diverse flanks, 12+=tight lock
    target_gc=0.50,                # exact expected G+C of the variable region (the default for ACGT)
    max_homopolymer=4,
    forbidden_patterns=["GTCTTGAT", "CGCTTGAC"],   # optional primer/RE seeds (+ RC)
    primer_3p="GTCTTGATTCGCTTGACGCTGCTG",          # runs/patterns across this junction are excluded too
    stem_len=6,                                    # optional: reject >=6-bp stems via batch resampling
    unique=True,                                   # optional: deduplicate exact probes
    seed=42,
)
assert cal_dna["reached_target"]   # False (with a warning) if the KL target exceeds table capacity

# (b) 6-letter 5mC focused array (native base-6 flat de Bruijn KL-Boltzmann sampling)
mod_pilot = OccupancyGkmModel.load("ets1_mod_upbm.pt")
focused_mod, cal_mod = design_focused_pbm_probes(
    mod_pilot,
    n_probes=10_000,
    var_len=25,
    target_excess_kl_nats=4.0,
    target_gc=0.50,                # chemical G+C of the variable region: C, M, W and G all count
    target_mod_frac=0.15,          # share of modified symbols (M and W); mod_symbols="M" counts one strand
    max_homopolymer=3,             # bans runs of 4 or more ...
    hazard_identity="chemical",    # ... of chemical bases (default "symbol": of the 6 symbols)
    clamp_5p="GCG",
    clamp_3p="GCG",
    stem_len=6,
    unique=True,
    seed=42,
)
assert cal_mod["reached_composition_targets"]          # expected_gc / expected_mod_frac hold the solved values
print(cal_mod["realized_gc_frac"], cal_mod["realized_mod_frac"])   # what the drawn probes actually contain
```

**Composition on modified alphabets.** Four of the six `ACMWGT` symbols are chemically C or G and two are modified, so a design without composition targets is about two-thirds G+C and one-third modified bases. `target_gc` and `target_mod_frac` each add one Lagrange multiplier to the sampler, solved together with the focus dial so that the expected chemical G+C and the expected share of modified symbols of the variable region equal the targets exactly; `target_excess_kl_nats` keeps its meaning (nats spent on the motif, measured from the composition-matched background). Measured on 10,000 probes (25-bp variable region, `GCG` clamps, chemical run rule, 4 nats, a random $6^8$ table): 64.7% G+C and 32.5% modified without targets; 50.0% and 15.1% with `target_gc=0.50, target_mod_frac=0.15`, the 4.00-nat target still reached, in 1.5 s instead of 0.65 s on an A40 (12 s instead of 6 s on 4 CPU threads). Three things to know: the targets apply to the **variable region** (with `GCG` clamps a 50% variable region gives a 60% full probe); `target_gc="auto"` (the default) still means 0.5 for `ACGT` and no target on other alphabets; and combinations no symbol mix can satisfy (every modified symbol of `ACMWGT` is a C or a G, so `target_mod_frac=0.5` with `target_gc=0.1` is impossible) raise a `ValueError` before anything is solved. Custom alphabets need `chem_map`; a Markov background `p0` remains DNA-only.

Focused design enforces homopolymer runs and forbidden patterns by construction across both the variable region and its junctions with clamps and primers. Passing `stem_len=6` and `unique=True` additionally filters internal reverse-complement stems and duplicate probes via calibrated batch rejection sampling (default `stem_len=None`, `unique=False` leaves stems unfiltered; `audit_pbm_probes` reports stem rates and uniqueness).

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

# q is inferred from len(alphabet); comp is validated as an involution
model_6ma = OccupancyGkmModel(alphabet=ALPHA_6MA, comp=COMP_6MA, l=8, k=5)

# Single-stranded arrays (no reverse-complement averaging):
ss_model = OccupancyGkmModel(alphabet=ALPHA_6MA, comp=COMP_6MA, l=8, k=5, rc_symmetric=False)

# Generate a universal 6mA order-7 array directly on base 6:
cyc_6ma = generate_qary_eulerian_debruijn(q=6, order=7, seed=42)
probes_6ma = slice_debruijn_to_probes(cyc_6ma, order=7, var_len=25, alphabet=ALPHA_6MA)
audit_pbm_probes(probes_6ma, alphabet=ALPHA_6MA, comp=COMP_6MA, var_start=3, var_end=28)

# For custom alphabets, provide chem_map to enable the chemical-level hazard report
# (and hazard_identity="chemical" in the designers):
audit_pbm_probes(probes_6ma, alphabet=ALPHA_6MA, comp=COMP_6MA, var_start=3, var_end=28,
                 chem_map="ACGTAT")          # Y (6mA) is an adenine, Z is a thymine
# For the 8-letter alphabet above: chem_map="ACCCGGGT"
```

---

### Recipe 7: Held-Out Validation & Choosing `lam` (`val_frac`, `fit_cv`)

```python
import pandas as pd
from gkmpbm import OccupancyGkmModel, fit_cv, plot_fit_diagnostics

model = OccupancyGkmModel(l=11, k=7)

# (a) One extra argument: fit on 80% of the probes, report metrics on the other 20%
info = model.fit(seqs, y, val_frac=0.2)
print(info["val_r"], info["val_rho"], info["val_top_precision"], info["val_kmer_median_r"])

# (b) Choose lam on held-out probes, then refit on every probe with the winner
cv = fit_cv(model, seqs, y, lam="auto", val_frac=0.2, return_predictions=True)   # n_folds=5 for K-fold CV
print(cv["best_lam"], cv["val_r"], cv["overfit_gap"])        # overfit_gap = train_r - val_r
print(pd.DataFrame(cv["path"]))                              # held-out metrics of every lam tried

# (c) One QC figure: held-out probes, k-mer medians, 5'->3' positional profile (needs matplotlib)
held_out = [seqs[int(i)] for i in cv["val_index"]]
fig, metrics = plot_fit_diagnostics(model, held_out, cv["val_y"], pred=cv["val_pred"], path="fit_qc.png")
```

* **What is reported.** `val_r` / `val_rho` (probe-level Pearson / Spearman), `val_top_precision` (the share of the top 1% predicted probes that are among the top 1% measured; `top_frac` changes the 1%), `val_kmer_median_r` / `val_kmer_median_rho` (predicted against observed median signal of every double-stranded k-mer, with `kmer_k` chosen so that each k-mer sits on enough held-out probes), `val_mse`, and `train_r` for comparison. `pbm_fit_metrics`, `evaluate_pbm_model` and `kmer_median_table` compute the same numbers for any model and probe set.
* **Replicate spots stay together.** Probes with identical sequences are always put on the same side of a split, so technical replicates cannot leak the answer into the held-out set.
* **`lam="auto"`** tries `50, 100, 200, 400, 800` for the occupancy model and `1e2 … 1e5` for the linear models; pass your own list instead. `select_by` names the held-out metric that decides (default `"r"`). The cost is one fit per value (per fold), plus the refit.
* **Which model you get back.** The held-out numbers describe the model fitted on the training part. `model.fit(..., val_frac=0.2)` leaves that **80%-trained** model in place. `fit_cv(..., refit=True)` (the default, also used by `gkmpbm fit --val-frac 0.2`) then refits on all probes with the chosen `lam`; pass `refit=False` / `--no-refit` to keep the split model the numbers were measured on.
* **Small arrays.** A large `overfit_gap` on an `8×15K` chamber is the signal to raise `lam` or lower `l`. With few held-out probes the top-1% precision is coarse (20% of 15,000 probes leaves 30 probes in the top 1%).
* Works for `OccupancyGkmModel`, `QaryPrimalGkmModel`, `PrimalGkmModel` and (validation only, it has no `lam`) `BiophysicalPwmBaseline`. With a response transform the metrics are in the fitted units and `val_r_raw` adds the correlation in the original units.

---

### Recipe 8: Assemble an Order-Ready Chip & Export It (`assemble_chip`, `export_order`)

```python
from gkmpbm import assemble_chip, export_order

chip, info = assemble_chip(
    focused_dna,                      # full-length probes, flanks included (list, or table with a seq column)
    chip_format="8x15K",              # an Agilent SurePrint format, or n_features=... for any other array
    n_replicates=4,                   # every probe four times, each copy under its own ID
    positive_sites=["TGACTCA"],       # consensus embedded at 5 offsets x both orientations
    model=dna_pilot,                  # optional: negatives = the random backgrounds it predicts lowest
    seed=0,
)
chip.to_csv("chip_layout.csv", index=False)                  # keep this: it maps scanner output back to sequences
export_order(chip, "agilent_upload.txt", vendor="agilent")   # tab-delimited ProbeID / Sequence

# Chemically synthesised modified oligos with IDT codes: one strand, both strands, or one hairpin
export_order(focused_mod[:96], "idt_hairpins.tsv", vendor="idt", alphabet="ACMWGT", strands="hairpin")
#   AMGT...  ->  A/iMe-dC/GT...      (W is written as a plain G: its methyl group sits on the other strand)
```

* **What assembly adds.** `n_replicates` copies of every probe under unique IDs (`L0001r1`, `L0001r2`, …); negative controls (random variable regions between the library's own flanks, free of homopolymer runs and of every positive site; about 1% of the array by default); positive controls (each consensus site placed at several offsets on both strands, which also reads out position and orientation dependence); filling to the **exact** feature count (`fill="replicates"` adds extra copies of randomly chosen library probes; `"negative"` and `"none"` are the alternatives); and a shuffled order (`layout="blocked"` keeps the copies of a probe in separate blocks for platforms that print in file order). Constant flanks are detected from the probes; `info` reports every count.
* **Array sizes.** `AGILENT_FORMATS` holds the feature grid of `8x15K` … `1x1M` and, as the default capacity, the number of features Agilent lists as available for your own probes on custom gene-expression designs (15,208 of 15,744 on `8x15K`). The control grid differs between design types, so compare with the number eArray / SureDesign shows for your design and pass `n_features=...` if it differs.
* **Agilent upload rules that are checked.** Unique probe IDs of at most 15 characters without quotes, slashes or angle brackets; sequences of 20–60 nt over `ACGT`; at most 200,000 rows per file (longer lists are split into `_part1`, `_part2`, …).
* **Modified bases.** In-situ arrays are synthesised from A/C/G/T, so `vendor="agilent"` and `vendor="pool"` refuse a modified alphabet (`project_modified=True` writes the chemical bases instead, for workflows that add the modification afterwards, and reports how many probes became identical). `vendor="idt"` writes `M` as `/5Me-dC/`, `/iMe-dC/` or `/3Me-dC/` by position and `W` as a plain `G`; because `W` marks a methyl group on the **other** strand, order `strands="both"` (two oligos per probe, `_t` and `_b`) or `strands="hairpin"` (`probe + loop + reverse complement`) to get it, and `strands="top"` warns when it is being left out. Other alphabets take `mod_codes={"H": IDT_MOD_CODES["5hmC"], "J": "G", ...}`. The hairpin loop (`GAAA` by default) is a parameter, not a tested recommendation.
* **Oligo pools.** `vendor="pool"` writes a `name,sequence` CSV of the distinct sequences; copy the two columns into your vendor's current template (this package does not reproduce vendor templates).

---

### Recipe 9: From Scanner Output to a Fitted Model (`read_scan`, `normalize_pbm_slide`)

```python
import pandas as pd
from gkmpbm import OccupancyGkmModel, normalize_pbm_slide, read_scan

scan = read_scan("slide12.gpr")                   # GenePix .gpr or Agilent Feature Extraction .txt
chip = pd.read_csv("chip_layout.csv")             # from assemble_chip: probe_id -> seq

table, qc = normalize_pbm_slide(scan, probe_map=chip)   # seq, y, n_spots, y_sd, role, base_id
print(qc)                                               # columns used; spots flagged, dropped and kept

model = OccupancyGkmModel(l=11, k=7)
info = model.fit([s[3:39] for s in table["seq"]], table["y"].to_numpy(),      # adjust slice to [var_start:var_end]; fits on 80%
                 y_transform="shifted_log", val_frac=0.2)
```

With the defaults, `normalize_pbm_slide` subtracts the local background, drops spots the image analysis flagged (GenePix `Flags < 0`; Agilent non-uniformity outliers and manual flags) and the vendor's own control features, normalizes the protein signal by the amount of DNA on each spot, removes the spatial trend across the slide, and takes the median over the replicate spots of each sequence.

* **Channels.** In a `.gpr` the protein channel defaults to 488 nm, else 635 nm, and the DNA stain (Cy3-dUTP) to 532 nm; in an Agilent file to the red and green channels. Name them yourself with `signal=635` / `dna_signal=532` (a wavelength or a column name). A DNA scan saved in its own file goes in as `dna_scan=read_scan("cy3.gpr")`; without any DNA channel that step is skipped and `qc["dna_method"]` says `"none"`.
* **DNA normalization.** The DNA signal expected from a probe's sequence is fitted by linear regression on its trinucleotide counts; the protein signal is divided by observed / expected; spots whose ratio leaves `(0.5, 2)` are dropped (`dna_ratio_range`). Without sequences, `dna_method="ratio"` divides by the DNA signal relative to its median.
* **Spatial detrending.** Each spot is divided by the ratio of the median of its 15 × 15 neighbourhood to the median of the array (`detrend="subtract"` for signals near zero, `detrend=None` to skip, `detrend_window` to resize).
* **Saturated spots** are kept (they are the strongest binders), counted in `qc["n_saturated"]` and announced with a warning; `drop_saturated=True` removes them.
* **Several arrays on a slide.** Each GPR block is normalized on its own; `block=3` selects one. `aggregate=None` returns one row per feature with every intermediate column (`signal`, `dna`, `dna_expected`, `dna_ratio`, `flagged`, `kept`).
* **Status.** The steps are modelled on the published universal-PBM analysis (Berger et al. 2006; Berger & Bulyk 2009) but this is an independent implementation: it has not been compared with the Universal PBM Analysis Suite, and in this release it was tested on simulated files written in the two formats, not on real scans. Check `qc` and the first rows of the table against your scanner software the first time you use it.

---

### Recipe 10: Interpretation & Figures (`ism`, `modification_scan`, Energy Logos)

```python
from gkmpbm import (energy_matrix, ism, modification_scan,
                    plot_energy_logo, plot_ism_heatmap, plot_modification_scan)

probe = "ATGACTTCCGATGACATGATAGTCA"

tab = ism(mod_model, probe)                      # 25 x 6 table: ddG (kT) of every single substitution
plot_ism_heatmap(tab).figure.savefig("ism.png", dpi=200)

scan = modification_scan(mod_model, probe)       # every CpG in its four states: CG, MG, CW, MW
plot_modification_scan(scan).figure.savefig("cpg_scan.png", dpi=200)

plot_energy_logo(mod_model).figure.savefig("logo.png", dpi=200)   # energy matrix around the top l-mer
energy_matrix(mod_model, "CTTCMG")               # ... or around any site you name, as a table
```

* **What ΔΔG means here.** The effective affinity of a sequence is the sum of the Boltzmann weights of its sites, $K(s) = \sum_t e^{v[u_t]}$, and $\Delta\Delta G = -\big(\log K(\text{mutant}) - \log K(\text{reference})\big)$ in units of $kT$: **positive = weaker binding**. It does not depend on protein concentration, saturation or position on the probe. `output="pred"` reports the change of the predicted signal instead; the linear models always do, because their table is a signal contribution, not an energy.
* **Probe or motif.** Any length works. A sequence shorter than the model's `l` is averaged over all flanking contexts exactly, so `modification_scan(model, "CTTCCG")` gives the effect on the site itself, while scanning a whole probe gives the smaller effect on the probe's total affinity (its other windows dilute it).
* **Strand-specific methylation.** For `CG` on `ACMWGT` the columns are `CG` (reference), `MG` (5mC on the strand as written), `CW` (5mC on the opposite strand) and `MW` (both); the last row switches every CpG together. `context="C"` scans single cytosines; custom alphabets work through `chem_map`.
* **Energy logos.** `energy_matrix` is the in-silico mutagenesis of the best site scored on its own: the additive summary of the table around its optimum (it ignores interactions between positions, which the full table keeps). Letters above the axis favour binding; a modified symbol is drawn in the colour of its base (`M` in C's blue, `W` in G's yellow).
* **How far to trust the numbers.** They are the fitted model's energies: regularization shrinks them toward zero and they are as good as the held-out fit (Recipe 7). Read them as relative effects.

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

# Audit any existing probe CSV or TXT (reports both symbol-level and chemical-level hazards)
gkmpbm audit --input mod_47k_safe.csv --alphabet ACMWGT --var-start 3 --var-end 28 --kmer-sizes 6,7

# Fit 4-letter Ex-uPBM & print top 15 11-mers
gkmpbm fit --csv GSM9039581_to_DNADataset_ETS1.csv.gz --trim-3p 18 --l 11 --k 7 --top-lmers 15 --save-model ets1.pt

# Fit 6-letter 5mC Mod-uPBM & score motifs
gkmpbm fit --csv GSM9039575_to_DNADataset_ETS1.csv.gz --trim-5p 3 --trim-3p 3 \
    --alphabet ACMWGT --l 8 --k 5 --top-lmers 15 --save-model ets1_mod.pt

# Generate 10K focused DNA or 5mC probes (auto-selects max-homopolymer=4 for q=4, 3 for q=6)
gkmpbm design-focused --model ets1.pt     --n-probes 10000 --var-len 36 --kl-nats 5.0 --out focused_dna.csv
gkmpbm design-focused --model ets1_mod.pt --n-probes 10000 --var-len 25 --kl-nats 4.0 --clamp-5p GCG --clamp-3p GCG \
    --hazard-identity chemical --out focused_mod.csv
# ... at 50% chemical G+C and 15% modified bases in the variable region
gkmpbm design-focused --model ets1_mod.pt --n-probes 10000 --var-len 25 --kl-nats 4.0 --clamp-5p GCG --clamp-3p GCG \
    --hazard-identity chemical --gc 0.50 --mod-frac 0.15 --out focused_mod_gc50.csv

# Held-out validation, lam chosen on held-out probes, QC figure
gkmpbm fit --csv pbm.csv --l 11 --k 7 --lam auto --val-frac 0.2 --diagnostics-plot fit_qc.png --save-model tf.pt

# Order-ready Agilent 8x15K: 4 replicates, controls, exact feature count; upload file + layout table
gkmpbm export-order --input focused_dna.csv --chip-format 8x15K --replicates 4 --positive-site TGACTCA \
    --out agilent_upload.txt --out-chip chip_layout.csv
# Methylated hairpins for chemical synthesis (IDT modification codes)
gkmpbm export-order --input focused_mod.csv --alphabet ACMWGT --vendor idt --strands hairpin --out idt_hairpins.tsv

# Scanner output (.gpr or Agilent FE) -> normalized (seq, y) table, ready for `gkmpbm fit --csv`
gkmpbm read-scan --scan slide12.gpr --probe-map chip_layout.csv --out pbm.csv

# In-silico mutagenesis heatmap, CpG methylation scan, energy logo of the top site
gkmpbm ism --model ets1_mod.pt --seq ATGACTTCCGATGACATGATAGTCA --plot ism.png
gkmpbm ism --model ets1_mod.pt --seq ATGACTTCCGATGACATGATAGTCA --mod-scan --plot cpg_scan.png
gkmpbm ism --model ets1_mod.pt --logo logo.png
```

Useful flags: `fit --y-transform {none,asinh,log1p,log,log2,shifted_log,sqrt,rank_normal}`, `fit --y-clip-quantiles LO,HI`, `fit --asinh-cofactor`, `fit --basis-mode {gkm,left_anchored,full_span,span_anchored}`, `fit --no-standardize-y`, `fit --lam` (a number, or `auto`; default `200` for the occupancy model, `10000` for `--linear`), `fit --lam-grid 50,200,800`, `fit --cv-folds 5`, `fit --select-by {r,rho,top_precision,kmer_median_r,kmer_median_rho,mse}`, `fit --no-refit`, `design-universal --primer-3p`, `--require-full-cycle`, `--max-repair-iters`, `design-focused --stem-len 6 --unique`, `design-focused --mod-symbols M`, `audit --forbid-pattern`, `export-order --n-features N --fill {replicates,negative,none} --layout {random,blocked}`, `read-scan --signal 635 --dna-scan cy3.gpr --block 3 --aggregate none`, `ism --output pred --context C --out table.csv`, and `--chem-map` for custom alphabets. Run any subcommand with `--help`.

---

## Runnable Examples

```bash
python examples/01_fit_ex_upbm_and_flanks.py --demo
python examples/02_fit_mod_upbm_5mc.py --demo
python examples/03_design_custom_pbm_arrays.py --demo
python examples/04_wetlab_last_mile.py --demo --out-dir last_mile_demo
```

Scripts 1–3 also support `--csv path/to/data.csv.gz` (run with `--help` for all flags). Script 4 runs the 0.3 additions end to end on simulated data (validated fit, interpretation figures, composition-controlled design, an `8×15K` order file, and a simulated `.gpr` read back into a model) and writes its files and figures to `--out-dir`.

---

## What to Expect on Real Data

Recipes 1 and 2 evaluated on the published ETS1 and EGR1 arrays (`GSE299470`–`GSE299472`) using a random 80/20 probe split yield:

| Array | Probes | Model `(q, l, k)` | Held-out Pearson r | Held-out Spearman | Linear ridge baseline (Pearson) |
|---|---:|---|---:|---:|---:|
| ETS1 `Ex-uPBM` (`GSM9039581`) | 412,710 | `(4, 11, 7)` | 0.645 | 0.29 | – |
| EGR1 `Ex-uPBM` (`GSM9039582`) | 412,710 | `(4, 11, 7)` | 0.785 | 0.55 | – |
| ETS1 `Mod-uPBM` (`GSM9039575`) | 47,061 | `(6, 8, 5)` | 0.156 | 0.16 | 0.142 |
| EGR1 `Mod-uPBM` (`GSM9039576`) | 47,061 | `(6, 8, 5)` | 0.637 | 0.66 | 0.597 |

How to interpret these numbers:

* **All-probe vs. motif-level metrics.** Because these correlations span every probe on a universal array — the vast majority of which carry no high-affinity binding site — active probes form a steep right tail that compresses all-probe Pearson $r$, especially on `GSM9039575` (`ETS1 Mod-uPBM`). Canonical $k$-mer medians, top-1% active-probe precision, and strand-specific `CTTCMG` vs. `CTTCCW`/`CTTCMW` comparisons capture binding specificity directly (see [docs/afek_pbm_5page_walkthrough.pdf](docs/afek_pbm_5page_walkthrough.pdf), pp. 1–3).
* **Variance-stabilizing transforms.** On the same 80/20 splits, passing `y_transform="shifted_log"` or `"asinh"` substantially improves held-out probe rank correlation on heavy-tailed arrays (ETS1 `Ex-uPBM` Spearman `0.291 → 0.499–0.508`, `k=8` median Spearman `0.892 → 0.904–0.910`; ETS1 `Mod-uPBM` Spearman `0.158 → 0.229–0.237`, `k=6` median Spearman `0.534 → 0.553–0.568`; EGR1 `Ex-uPBM` Spearman `0.555 → 0.605–0.606`). Winsorizing alone (`y_clip_quantiles=(0.0, 0.999)`) raises ETS1 `Mod-uPBM` raw-scale Pearson `r` from `0.156 → 0.219` (`6`-mer median Pearson `0.543 → 0.644`).
* **Scale invariance.** Internal response standardization keeps predictions and held-out correlations invariant under affine rescaling of `y` (e.g., `1000·y + 500`). See [CHANGELOG.md](CHANGELOG.md) for release-to-release numerical details.
* **Fit speed.** On an NVIDIA A40, fitting takes `~4–9 s` for 412K-probe `Ex-uPBM` arrays and `~1 s` for 47K-probe `Mod-uPBM` arrays.

---

## Practical `(q, l, k)` Sizing Guide

| Regime | Recommended `(q, l, k)` | Lookup table $q^l$ | A40 GPU fit | 4 CPU threads |
|---|---|---:|---:|---:|
| `Ex-uPBM` (`PBM10` 37K – `PBM12` 932K) | `(4, 11, 7)` | `4,194,304` | 3.4–9.2 s (0.5 GiB at 932K) | 80–115 s (32K probes) |
| Small `Ex-uPBM` (`PBM9` 9K) | `(4, 9, 6)` or `(4, 11, 7)` | `262K`–`4.2M` | 1–5 s | 5 s at `(4, 9, 6)` |
| Larger window | `(4, 12, 8)` | `16,777,216` | 9.8 s (32K, 1.2 GiB) | ~354 s (32K, est.) |
| `5mC Mod-uPBM` (15K–47K) | `(6, 8, 5)` | `1,679,616` | 0.9–1.0 s | 8 s |
| Custom 8-letter (`5mC + 5hmC`) | `(8, 6, 4)` | `262,144` | 0.7 s (15K–47K, 0.3 GiB) | 2.5 s (15K) |
| Custom 8-letter (`5mC + 5hmC`) | `(8, 7, 4)` | `2,097,152` | 0.8 s (15K–47K, 0.3 GiB) | 7.3 s (15K) |

> Timings use 320 optimizer steps (260 for `q=6` and `q=8`) on 36-bp DNA (42-bp real for `GSM9039581`) and 25-bp modified-base probes. Keep `l <= 8` for `q = 6` (`6^9 = 10.1M`) and `l <= 7` for `q = 8` (`8^8 = 16.8M`) for fast, memory-light fits on single GPUs or laptops.

---

## Supported Array Sizes & Design Throughput

Measured end-to-end timings across standard Agilent microarray formats (CPU: 4 threads; GPU: NVIDIA A40):

| Design mode | Alphabet & order / model | Probes (chip format) | Runtime | Notes |
|---|---|---:|---:|---|
| 1× Eulerian universal | `q=4` DNA, `order=9` (`var=36`) | 9,363 (`8×15K`) | 0.5 s CPU | 100% of $4^9$ 9-mers |
| 1× Eulerian universal | `q=4` DNA, `order=10` (`var=36`) | 38,837 (`4×44K`) | 2.2 s CPU | 100% of $4^{10}$ 10-mers |
| 1× Eulerian universal | `q=4` DNA, `order=11` (`var=36`) | 161,320 (`4×180K`) | 8.9 s CPU | 100% of $4^{11}$ 11-mers |
| 1× Eulerian universal | `q=4` DNA, `order=12` (`var=29`) | 932,068 (`1×1M`) | 37.8 s CPU | 100% of $4^{12}$ 12-mers (`3.5 GiB` RAM incl. audit) |
| 1× Eulerian universal | `q=6` 5mC, `order=7` (`var=25`) | 14,734 (`8×15K`) | 0.5 s CPU | 100% of $6^7$ 7-mers (`CV = 0.034`) |
| 1× Eulerian universal | `q=6` 5mC, `order=8` (`var=25`) | 93,312 (`4×180K`) | 3.0 s CPU | 100% of $6^8$ 8-mers |
| 1× Eulerian universal | `q=6` 5mC, `order=9` (`var=25`) | 592,806 (`1×1M`) | 19.0 s CPU | 100% of $6^9$ 9-mers |
| 1× Eulerian universal | `q=8` 5mC+5hmC, `order=6` (`var=25`) | 13,108 (`8×15K`) | 0.4 s CPU | 100% of $8^6$ 6-mers |
| 1× Eulerian universal | `q=8` 5mC+5hmC, `order=7` (`var=25`) | 110,377 (`4×180K`) | 3.3 s CPU | 100% of $8^7$ 7-mers |
| 1× Eulerian universal | `q=8` 5mC+5hmC, `order=8` (`var=25`) | 932,068 (`1×1M`) | 28.6 s CPU | 100% of $8^8$ 8-mers (`3.6 GiB` RAM incl. audit) |
| Constrained universal | `q=4` DNA, `order=9–11` + 24-bp primer | 9.4K–161.3K | 2.4–71.1 s CPU | 0.00% runs & stems (`stem_len=7` keeps 100% `(o-1)`-mer cov) |
| Constrained universal | `q=6` 5mC, `order=7` (symbol / chemical) | 14.7K–400K | 1.3–34.5 s / 3.8–103.2 s CPU | 0.00% hazards; 100% valid 6-mers (99.996–100% 7-mers at $\ge 177\text{K}$) |
| Constrained universal | `q=6` 5mC, `order=8` (symbol / chemical) | 93.3K–177K | 8.5–12.5 s / 25.9–45.0 s CPU | 0.00% hazards; 100% valid 7-mers |
| Constrained universal | `q=8` 5mC+5hmC, `order=6–7` (sym / chem) | 13.1K–110.4K | 0.7–6.8 s / 4.5–42.1 s CPU | 0.00% hazards; ~79% chemical G+C |
| Focused Boltzmann | `q=4` DNA, `(l=11, k=7)`, `GC=0.50` | 10K–1M | 3.9–21.6 s GPU (`48 s` CPU at 10K) | 100% unique, 0% runs/primer seeds (`1.3 GiB` VRAM) |
| Focused Boltzmann | `q=6` 5mC, `(l=8, k=5)`, chemical runs | 10K–1M | 1.0–3.9 s GPU (`7.2 s` CPU at 10K) | 100% unique, 0% chemical runs (`1.0 GiB` VRAM) |
| Focused Boltzmann + composition | `q=6` 5mC, random $6^8$ table, `GC=0.50`, `mod=0.15` | 10K | 1.5 s GPU (`12.1 s` CPU) | 50.0% chemical G+C, 15.1% modified (variable region); 0% chemical runs |
| Focused Boltzmann | `q=8` 5mC+5hmC, `(l=7, k=4)`, chem runs | 10K–177K | 1.3–1.7 s GPU (`9.7 s` CPU at 10K) | 100% unique, 0% chemical runs (`0.8 GiB` VRAM) |

> Eulerian timings cover cycle generation and slicing (auditing adds `0.03–50 s` depending on probe count and `k`). Constrained universal design reached 0% hazards across all tested budgets up to `400K` probes in pure CPU NumPy (`<= 1.4 GiB` RAM). Focused design scales linearly in sampling up to `1M` probes; for `(l=12, k=8)` DNA or `(l=9, k=6)` 5mC, A40 focused design takes `14.5–17.4 s` (`3.4 GiB` VRAM) and `5.3–5.4 s` (`2.0 GiB` VRAM), respectively.
