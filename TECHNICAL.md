# `gkmpbm` Technical Guide (Plain English)

This guide explains **how every piece of `gkmpbm` actually works under the hood** — why we designed it this way, what the equations mean intuitively, and where the speed and accuracy come from — without assuming a computer-science or statistical-mechanics background.

For copy-paste code snippets, see [README.md](README.md). For benchmark plots on real `ETS1` and `EGR1` data (`GSE299470`–`GSE299472`), see [docs/afek_pbm_5page_walkthrough.pdf](docs/afek_pbm_5page_walkthrough.pdf).

---

## 1. The Big Idea: Combining Biophysics with Multi-Base Sequence Context

Suppose you have a 36-bp universal PBM probe incubated with a purified transcription factor (TF) like `ETS1`. Slide an 11-bp window along that probe: there are `36 - 11 + 1 = 26` overlapping 11-mers.

On a bright probe, **usually only 1** of those 26 windows contains a real binding site, and the other **25 windows are random unbound spacer DNA**. That simple physical picture explains why three standard methods each miss half the story:

| Approach | What it gets right | What it misses |
|---|---|---|
| **Empirical $k$-mer medians** (`8-mer` E- or median scores) | Non-parametric, handles arbitrary epistasis inside $k$ bp | Needs many probes per $k$-mer; cannot extrapolate to 10–11 bp flanks or unseen modified 9-mers |
| **Energetic Langmuir PWM** (*Bayer & Afek, NAR 2025, Eq. 6–7*) | Gets the **biophysics** right: a sigmoid turns off the 25 unbound windows and learns glass-to-solution steric decay | Assumes every base contributes independently ($E = \sum_i e_i(b_i)$), missing dinucleotide shape, flanking coupling, and strand-specific 5mC interactions |
| **Linear gapped $k$-mer regression** (`QaryPrimalGkmModel`) | Captures rich multi-base interactions across 11 bp (`w` shared across mismatches) | Sums all 26 windows linearly — so 25 noisy unbound windows dilute the 1 real binding site |
| **`OccupancyGkmModel` (this package)** | **Both:** puts a full gapped $k$-mer free-energy table $v$ *inside* the Langmuir sigmoid + steric curve $\alpha_t$ | Only models local sequence grammar up to width $l$ (typically 8–11 bp) per binding site |

The entire model fits on one line:

$$\hat{y}_i \;=\; c_0 \;+\; c_1 \sum_{t=1}^{W} \underbrace{\alpha_t}_{\substack{\text{5'→3' steric}\\\text{accessibility}}} \cdot \underbrace{\sigma\!\big(v[u_{i,t}] + \mu\big)}_{\substack{\text{binding probability}\\\text{of window } t}}$$

* **`v[u]`** is a single flat lookup table of binding free-energy scores (one number for every possible $l$-mer `u`).
* **`mu` ($\mu$)** acts like the chemical potential / TF concentration threshold: neutral spacer windows have $v[u] \approx 0$ and negative $\mu$ (say $\mu \approx -3.5$), so $\sigma(-3.5) \approx 0.03$ — essentially **turned off**. Strong motifs push $v[u] + \mu > 0$, flipping the switch smoothly toward $1.0$ (saturation: a single site cannot be more than 100% bound).
* **`c_0` and `c_1`** convert total occupancy into fluorescence intensity units (`c_0` = background baseline, `c_1` = signal per fully occupied binding site).
* **`alpha_t` ($\alpha_t$)** is a smooth curve (normalized to mean `1.0`) along the probe from the free solution 5' end to the glass-tethered 3' primer end. On real `ETS1`/`EGR1` arrays, it spontaneously learns a ~2× drop from free solution (`~1.5–1.6`) down to the glass surface (`~0.75`).

---

## 2. How Gapped $k$-mers Work (`w` vs. `v`) — And Why It Works for Any Alphabet Size $q$

Why don't we just learn one independent number for every $l$-mer in `v`?
* For 4-letter DNA at $l = 11$, there are $4^{11} = 4{,}194{,}304$ possible 11-mers.
* For 6-letter 5mC DNA at $l = 8$, there are $6^8 = 1{,}679{,}616$ possible 8-mers.

Many of those $l$-mers appear on only a handful of probes (or zero probes in a held-out fold). Independent weights would memorize noise and fail to predict mutations.

### Sharing strength across mismatches with gapped templates (`w`)
Instead of learning $q^l$ disconnected weights, we put the trainable weights **`w`** on **gapped $k$-mers** inside the $l$-bp span (e.g., for $l=8, k=5$, patterns like `X.XX.X.X`, where `X` = base kept and `.` = ignored wildcard gap).

* Every concrete $l$-mer matches one $k$-mer in each template. Its table entry `v[u]` is simply the **sum of those matching template weights** (averaged with its reverse complement so both DNA strands get the exact same score):
  $$v \;=\; S_{\text{rc}}\, M^\top w$$
* Two $l$-mers that differ by 1 base still share most of their gapped templates — so observing a motif once automatically informs its 1- and 2-mismatch neighbors!
* **Why `"span_anchored"`?** When sliding an $l$-bp window one base at a time across a probe, a template with a leading wildcard (`.XXXXX..`) is just a right-shifted duplicate of a template starting with `X` (`XXXXX...`) in the *next* sliding window. Pinning position `0` (and position `l-1` in `build_qary_gapped_masks`) removes redundant shifted copies and regularizes narrow and wide motifs more evenly.

### Two fast implementations under the hood
* **Fast 2-bit DNA path (`q = 4`, `ACGT`, default `l=11, k=7`):** Packs each base into 2 bits using a transition-aligned order (`A=0, G=1, C=2, T=3`) where **bitwise XOR with `3`** instantly gives the Watson-Crick complement (`A↔T`, `G↔C`). On Linux NVIDIA GPUs, custom Triton kernels compute `w → v` and its exact adjoint `c → g` directly in L2 cache. On CPU/Mac, a vectorized PyTorch fallback produces identical results.
* **General base-$q$ radix-tensor path (`q = 6` `ACMWGT`, `q = 8`, or any custom alphabet):** Reshapes `v` as an $l$-dimensional cube of shape `(q, q, ..., q)`. Summing over gap positions (`project_qary_lmer_to_gkm`) is literally `tensor.sum(dim=gap_axes)`, and broadcasting `w` back into `v` (`project_qary_gkm_to_lmer`) is literally adding a reshaped tensor along the kept axes. That works cleanly for *any* alphabet size $q$ with zero bit-packing hacks and exact mathematical adjointness ($\langle M^\top w, c\rangle = \langle w, M c\rangle$).

---

## 3. Double-Stranded Modified-Base Alphabets & Involutions

A physical universal PBM probe is **double-stranded**. When you flip a double-stranded molecule 180° end-over-end, a TF sees the reverse-complement sequence on the opposite strand.

For 5-methylcytosine (`5mC`), knowing that the top strand has `C` is not enough — you must distinguish whether the `G` sitting across from it is paired with an unmethylated `C` or a methylated `5mC`:

```text
Top strand (5'→3'):     ... C  T  T  C  M  G ...
Bottom strand (3'←5'):  ... G  A  A  G  W  C ...   (read 5'→3': CWGAAG)
```

So we use 6 letters (`MOD_5MC_ALPHABET = "ACMWGT"`):
* `A ↔ T` (`0 ↔ 5`)
* `C ↔ G` (`1 ↔ 4`)
* `M ↔ W` (`2 ↔ 3`, where `M = 5mC` and `W = G opposite 5mC`)

In math, a pairing where "taking the complement twice returns the original letter" (`comp[comp[i]] == i`) is called an **involution**. `_resolve_q_alphabet_comp` automatically checks that:
1. All alphabet symbols are unique and match `q`,
2. Every entry of `comp` is in `[0, q)`, and
3. `comp[comp[i]] == i` for every base `i`.

That lets you plug in **any** double-stranded chemistry (`6mA`, `5hmC`, `5fC`, `8-oxoG`, or DNA mismatch channels) in two lines — or set `rc_symmetric=False` for single-stranded RNA/DNA arrays.

---

## 4. Training, Warm-Start, and Motif Scoring

### Step A: Fast matrix-free Conjugate Gradient (CG) warm-start
In `QaryPrimalGkmModel.fit_ridge` (and optionally as the warm-start inside `OccupancyGkmModel.fit`), minimizing squared error plus Ridge penalty $\lambda \|w\|_2^2$ gives a strictly convex linear system. We never build the giant $p \times p$ Hessian matrix; instead, CG only multiplies by $A \cdot p$ on the fly using `w → v → predictions → scatter-add → g + λw`. On a GPU, `6^8 = 1.68M` methylated 8-mers converge in **~0.02–0.2 s**.

In `OccupancyGkmModel.fit`, for `q=4` DNA we warm-start from a 35-iteration CG solution, **subsample rows randomly** (so CSVs pre-sorted by intensity `y` can never bias initialization!), rescale `v` into the active transition zone of the sigmoid ($\mu \approx -3.2$), and solve closed-form 1D linear regression for `(c_0, c_1)`.

### Step B: Joint AdamW fine-tuning
We then optimize `w`, `mu`, `c_0`, `c_1`, and the smooth positional log-weights `eta_pos` jointly using AdamW with a cosine learning-rate decay:
* Loss = `MSE(y_hat, y)` + L2 penalty on `w` + smoothness penalty `sum((eta_pos[t+1] - eta_pos[t])^2)` forcing $\alpha_t$ to vary smoothly across positions instead of overfitting single bp coordinates.
* Afterward, `self.v` is stored as a **single frozen `(q^l,)` table**, so `.save()` / `.load()` checkpoints are tiny, completely portable between GPU and CPU, and require no custom CUDA code at inference time.

### Step C: Scoring shorter or longer motifs (`score_short_motifs`)
Because `v` expects full $l$-mers (say 11-mers), how do we fairly score a shorter 8-mer flank (`TTCCGGAA`) or a 6-mer methylated core (`CTTCMG`)?
* For each alignment of the $m$-mer inside an $l$-bp box (`delta = l - m`, giving `delta + 1` alignments), we pad the remaining `delta` positions with **every possible flanking sequence** ($q^\delta$ combinations when `(delta + 1) * q^delta <= 4096`, otherwise 64 balanced random flanks), run the model with flat positional weights, and sum expected occupancy above baseline `c_0`.
* That turns a single $l$-mer model into an unbiased scorer for **any length** — even mixed-length lists like `["CTTCMG", "ACTTCMGGT"]`.

### Step D: Inspecting learned motifs (`.top_lmers()`)
`model.top_lmers(20)` deduplicates reverse-complement pairs (`u <= rc[u]`) and decodes the highest-energy $l$-mers straight to strings alongside their reverse complement, free energy `energy_v`, single-site Langmuir occupancy $\sigma(v+\mu)$, and predicted single-site intensity $c_0 + c_1 \sigma(v+\mu)$.

---

## 5. Universal Array Design: Native Base-6 Eulerian Cycles & Hairpin Repair

### Why classic shift-register generators bloated `Mod-uPBM` by 3.19×
A **de Bruijn cycle** of order $n$ over alphabet size $q$ is the shortest circular string that contains **every single length-$n$ word exactly once** (length $q^n$). Slicing it into overlapping 25-bp probes gives a universal array with minimal probe count.

Classic hardware/algebraic generators (LFSRs over finite fields $GF(q^n)$) only exist when **`q` is a prime power** ($2, 3, 4, 5, 7, 8, 9, \dots$). Because **$q = 6 = 2 \times 3$ is not a prime power**, earlier `Mod-uPBM` designs had to generate a cycle over **$q = 7$** ($7^7 = 823{,}543$) and overwrite the 7th letter — inflating chip size by $(7/6)^7 = \mathbf{3.19\times}$ (`47,061` probes instead of `14,734`) and leaving `~9.35%` of probes with long homopolymers or competing self-hairpins.

### Our fix: Hierholzer's Eulerian cycle directly on base 6
Think of the **de Bruijn graph**:
* Each **node** is a length-$(n-1)$ word ($6^6 = 46{,}656$ nodes).
* Each **directed edge** adds one new letter (`A, C, M, W, G, T`), forming one length-$n$ word ($6^7 = 279{,}936$ edges).
* Every node has **6 incoming edges and 6 outgoing edges**. A classic theorem by Euler says *any* balanced directed graph has an exact tour crossing every edge once — and Hierholzer's stack algorithm finds it in **~0.5 seconds** for **any $q \ge 2$**, prime power or not!
* We also sort homopolymer-extending edges *last* at every node so the raw cycle naturally avoids runs like `MMMM`.
* Result at `q=6, order=7, var_len=25`: **`14,734` probes cover 100.00% of all $6^7$ methylated 7-mers and 100.00% of all $6^6$ 6-mers** (3.19× more compact than `47,061`).

### Repairing synthesis & hairpin defects (`design_constrained_mod_upbm_probes`)
Even a clean Eulerian cycle still contains some homopolymers (`>= 4` identical letters, bad for synthesis/incorporation) and **internal reverse-complement stems** (`>= 6 bp` stem separated by a `>= 3 bp` loop, which fold into hairpins and compete with the 3' primer during double-stranding).

`design_constrained_mod_upbm_probes` packs orthogonal base-6 cycles up to your desired chip budget `n_probes` (e.g., `47,061`), then for every defective probe:
1. Tests all single-base substitutions touching the homopolymer or stem in **one vectorized batch**,
2. Keeps only edits that strictly reduce (ideally zero out) total violations,
3. Breaks ties by picking the edit that **replaces the most over-represented canonical 6-mer with the most under-represented 6-mer** across the entire array.

Result on `47,061` probes (~3.7 s): **`0.00%` homopolymers $\ge 4$, `0.00%` stems $\ge 6$ bp, and `100.00%` coverage of all valid 6-mers (`min = 27`, `median = 40`)**.

---

## 6. Pilot-to-Focused Array Design: Boltzmann Sampling & the $\Delta\mathrm{KL}$ Focus Dial

Suppose you ran one cheap universal pilot array, fitted `OccupancyGkmModel`, and now want a **10,000-probe custom chip** to measure flanks, cooperativity, and weak/moderate variants around the TF's true binding sites much more deeply.

### Why NOT just pick the top 10,000 highest-scoring probes?
The global highest-scoring sequence for an additive $l$-mer model is just the single best motif repeated end-to-end (`TTCCGGTTCCGGTTCCGG...`). That wastes the chip on redundant tandem repeats instead of sampling diverse flanking contexts.

### Exact flat $q^{l-1}$ de Bruijn KL-Boltzmann sampling
Instead, we define a probability distribution over **every valid length-$L$ probe `s`** simultaneously:

$$P_\beta(s) \;\propto\; \underbrace{P_0(s)}_{\text{uniform/background}}\;\cdot\;\underbrace{\mathbb{I}_{\text{safe}}(s)}_{\text{no banned runs/primers}}\;\cdot\;\exp\!\big(\beta\, S_{\text{sharp}}(s)\big)$$

* Because $S_{\text{sharp}}(s) = \sum_t \tilde{v}[u_t]$ only depends on the last $l-1$ letters at each step, a single left-to-right **forward-backward dynamic programming pass** on the $q^{l-1}$ de Bruijn graph computes the exact partition function $\log Z(\beta)$ and expected score $\mathbb{E}_\beta[S]$ over *all* $q^L$ possible probes (e.g., $4^{36} \approx 5 \times 10^{21}$ or $6^{25} \approx 3 \times 10^{19}$ sequences!) — using dense `(q, q^(l-2), q)` tensor contractions in `float64`.
* **Why `sharpen_lmer_table` comes first:** Before tilting, we zero out noisy background $l$-mers within `2.0 * sigma_MAD` of the median and smoothly `tanh`-cap extreme outliers at `4.0 * sigma_MAD`. That stops the sampler from wasting budget on background noise crumbs or locking onto one single outlier word.
* **The $\Delta\mathrm{KL}$ "Focus Dial" (`target_excess_kl_nats`):** Different TFs and models have differently scaled `v` tables, so raw temperature $\beta$ is hard to guess. Instead, you specify **how many nats of sequence information** to inject above a random safe background:
  $$\Delta\mathrm{KL}(\beta) \;=\; \beta\,\mathbb{E}_\beta[S] - \big(\log Z(\beta) - \log Z(0)\big)$$
  * `0 nats` = completely uniform synthesis-safe universal array.
  * `2–6 nats` (~3–9 bits) = **sweet spot for focused PBM arrays**: plants ~1 motif per probe while preserving rich diversity across all flanking bases and single/double mutants.
  * `12–16 nats` = tightly concentrates on near-consensus sites (higher active fraction, narrower flank spread).
* Once bisection solves $\beta$ for your target $\Delta\mathrm{KL}$, backward-guided ancestral sampling draws 10,000 **exact independent** synthesis-clean probes in ~1 second (with optional exact GC control via $\mu_{\text{GC}}$ on 4-letter DNA).

This works identically for **both** 4-letter `Ex-uPBM` (`4^10` graph) **and** 6-letter `Mod-uPBM` (`6^7` graph) inside `design_focused_pbm_probes`.

---

## 7. Practical Rules of Thumb & FAQ

* **Always trim constant primers and clamps before fitting.** Leaving an identical 18–24 bp 3' primer attached to every probe adds zero sequence variation and wastes ~35% of sliding-window compute (and creates false boundary $l$-mers). Use `--trim-5p` / `--trim-3p` in the CLI or slice `df["seq"]` in Python.
* **Which `(l, k)` should I pick?**
  * `q=4` DNA with $\ge 35\text{K}$ probes: `(l=11, k=7)`. Very small libraries (`~9K` probes): `(l=9, k=6)` or `(l=11, k=7)` with stronger `lam` (`300–500`).
  * `q=6` 5mC with `15K–47K` probes: `(l=8, k=5)`. Keep `l <= 8` on base 6 (`6^9 = 10.1M` gets heavy on laptops).
  * `q=8` (`5mC + 5hmC`): `(l=7, k=4)` or `(l=6, k=4)`.
* **Does `audit_pbm_probes` check `GCG` clamps too?** Yes! Homopolymers and internal hairpin stems are checked across the **full probe** (`clamp_5p + var + clamp_3p`), while 6-mer/7-mer coverage statistics are computed strictly inside `[var_start, var_end)` so constant clamps don't artificially inflate coverage counts.
* **Wait — why are `k6_valid_total_nonpal` slightly smaller than `k6_total_nonpal`?** On a 6-letter alphabet, a few 6-mers themselves contain a 4-bp homopolymer (e.g., `AAAACG`, `MMMMCT`). Banning homopolymers $\ge 4$ intentionally excludes those 288 non-palindromic 6-mers (`23,220 - 288 = 22,932` valid non-palindromic 6-mers), while achieving **100.00%** coverage of every valid 6-mer.
* **Can I run this on a Mac or CPU-only machine?** Yes — Triton is only imported when available on Linux CUDA GPUs; every function falls back automatically to pure PyTorch on CPU.
