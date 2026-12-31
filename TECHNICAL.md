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
* **`c_0` and `c_1`** convert total occupancy into fluorescence intensity units (`c_0` = intensity extrapolated to zero occupancy, `c_1` = signal per fully occupied binding site). `c_0` lies somewhat below the intensity of a real background probe, because every window of a real probe carries a little non-specific occupancy (see Step C in section 4).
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
* **Which templates? (`basis_mode`)** When sliding an $l$-bp window one base at a time across a probe, a template with a leading wildcard (`.XXXXX..`) is just a right-shifted duplicate of a template starting with `X` (`XXXXX...`) in the *next* sliding window. Three template sets are available on **both** code paths:
  * `"gkm"` — all $\binom{l}{k}$ templates (330 at `l=11, k=7`).
  * `"left_anchored"` — position `0` is always kept: $\binom{l-1}{k-1}$ templates (210). This removes the shifted duplicates and keeps exactly one copy of every template shape, including compact shapes narrower than the window (`XXXXX...`).
  * `"full_span"` — positions `0` and `l-1` are both kept: $\binom{l-2}{k-2}$ templates (126). Only shapes that stretch across the whole window; a subset of `"left_anchored"`.
* **The legacy name `"span_anchored"`** (still the default, so existing fits and checkpoints are unchanged) historically meant two different things: `"left_anchored"` on the fast 4-letter DNA path and `"full_span"` on the general base-$q$ path. A DNA model and a 5mC model fitted with the default therefore do **not** use the same template set. Pass an explicit name when you want to compare them like for like. `model.basis_mode` and saved checkpoints always hold the explicit name. Which of the two predicts better has not been benchmarked here.

### Two fast implementations under the hood
* **Shared-partial-sum projector (`gkmpbm.projection.SubsetSumProjector`; every alphabet, CPU or GPU, any float type):** View `v` as an $l$-dimensional cube of shape `(q, q, ..., q)`. The adjoint `c → g` needs, for every template, the sum of the cube over that template's gap positions. Templates that share gap positions share most of that work, so the projector arranges all needed position subsets in a tree: each node is obtained from its parent by summing **one** axis, and every template is a node. The forward map `w → v` runs the same tree bottom-up with broadcast-adds, which makes it the exact transpose ($\langle M^\top w, c\rangle = \langle w, M c\rangle$ to rounding). Summing one axis at a time replaces "one full pass over the cube per template" with a sequence of ever smaller sums.
* **Fast 2-bit DNA path (`q = 4`, `ACGT`, default `l=11, k=7`):** Packs each base into 2 bits using a transition-aligned order (`A=0, G=1, C=2, T=3`) where **bitwise XOR with `3`** gives the Watson-Crick complement (`A↔T`, `G↔C`). On Linux NVIDIA GPUs two Triton kernels compute `w → v` and `c → g` for float32 tensors. Each kernel visits every (template, $l$-mer) pair, so its cost grows as `n_templates × 4^l`, faster than the projector's. The package therefore routes by problem size (thresholds measured on an NVIDIA A40, in `lmer_table.py`): Triton for the adjoint up to `l = 10` and for the forward map up to `l = 11`; the projector above that (at the default `l=11, k=7` the adjoint takes 5–7 ms with the projector against 9–28 ms with the kernel), and always on CPU, for float64, or when Triton is not installed. Both routes agree to float32 rounding (tested).
* **Multiple GPUs:** Triton launches kernels on PyTorch's *current* CUDA device, not on the device of the tensors it is given. The package wraps every kernel launch in `torch.cuda.device(tensor.device)`, so `device="cuda:1"` is safe.
* **General base-$q$ path (`q = 6` `ACMWGT`, `q = 8`, or any custom alphabet):** uses the projector directly. It works for *any* alphabet size $q$ with no bit packing.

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

In `OccupancyGkmModel.fit` we warm-start from a 35-iteration CG solution, **subsample rows randomly** (so CSVs pre-sorted by intensity `y` can never bias initialization!), rescale `v` into the active transition zone of the sigmoid ($\mu \approx -3.2$), and solve closed-form 1D linear regression for `(c_0, c_1)`. The warm start is on by default for **every** alphabet (`warm_start_ridge=None`); it used to be skipped for non-DNA alphabets, where the thermodynamic model then lost to the plain linear one on the 5mC demo data (held-out r 0.904 against 0.924; with the warm start 0.940–0.952). Pass `warm_start_ridge=False` to start from `w = 0`.

### Step A2: The response is standardised before fitting (`standardize_y=True`)
Fluorescence comes in arbitrary units: raw counts in the tens of thousands, log-intensities around 8–12, z-scores around 0. Three ingredients of the fit silently depended on those units:
* **The penalty.** The loss is the mean squared error plus `lam / n · ||w||²`. The error scales with `y²` and the penalty does not, so multiplying `y` by 1000 made the same `lam` a million times weaker.
* **The optimiser step.** AdamW moves `c_0` and `c_1` by a roughly fixed amount per step (a few units over a whole fit): far too little when `y` is in the thousands, far too much when `y` is in hundredths.
* **The initial slope.** `c_1` is floored at `0.5`–`1.0` at initialisation, which is enormous when `y` is small.

On identical synthetic data at `l=11, k=7`, the held-out correlation of the original code was 0.962 with `y` as generated, 0.684 for `1000·y + 500` and 0.856 for `y / 100`. `fit` now standardises internally: it fits `(y − mean) / sd` and converts `c_0` and `c_1` back, so they are stored in **your** units and `predict`, `save` and `load` are unchanged. The same three inputs now give 0.965 each. `lam` therefore has one meaning whatever the units; the default 200 was within 0.005 of the best value in a sweep from 50 to 800. Pass `standardize_y=False` (with `warm_start_ridge=False` for non-DNA alphabets) to reproduce earlier fits closely (to float32 rounding on 5mC CPU, and within ~0.5% of response sd on DNA CPU where the new projector changes summation order while Adam's `eps=1e-8` is left un-floored).

Standardising fixes units only. For skewed fluorescence distributions or bright outlier spots, `fit` also exposes optional pre-fit transforms (`y_transform` in `RESPONSE_TRANSFORMS`: `"none"`, `"asinh"`, `"log1p"`, `"log"`, `"log2"`, `"shifted_log"`, `"sqrt"`, `"rank_normal"`), quantile winsorization (`y_clip_quantiles`), and `asinh_cofactor`. Transform metadata is stored inside the checkpoint so `predict(..., inverse_transform=True)` maps predictions back to raw units. Note that a `float32` response with a large offset relative to its spread (say `0.01·y − 3`) has already lost digits before it reaches `fit`.

`fit` returns `train_mse` and `train_r` (full training set, final parameters, your units) next to the last mini-batch loss, plus `y_center` and `y_scale`.

### How reproducible is a fit?
* **On a CPU**: bit-for-bit. Repeating a fit gives identical predictions, and the same data in three different units agree to 0.002% of the response standard deviation.
* **On a GPU**: not bit-for-bit, because gradients of the table lookup are accumulated by parallel scatter-adds whose order changes from run to run, but close. Largest difference between the predictions of four repeated identical fits on an A40, as a share of the response sd: **0.003% or less** in every setting tested (DNA `l=7, k=5`, `l=9, k=6` and the default `l=11, k=7` with 32,000 probes; 5mC `l=6, k=4` and `l=8, k=5`). The same data in three different units agree equally well, and GPU and CPU fits give the same held-out correlation to four decimals. Without standardisation the change of units moved predictions by 90–170% of the sd (rms).
* **Why this needed a fix.** The warm start leaves `c_0` and `c_1` exactly at their least-squares optimum, so on a full batch their first gradients are pure rounding noise. Adam's first step has size `lr` regardless of how small the gradient is, so that noise decided the direction of a full-size step: a coin flip. Repeated GPU fits, and CPU fits of the same data in other units, then differed by up to 2.6% of the response sd for small fits (0.2% at 5mC `l=8, k=5`). For these two parameters Adam's denominator is now floored at `1e-3` (in standardised units a gradient that small is negligible), which removes the flip and leaves accuracy unchanged to four decimals. With `standardize_y=False` the optimiser is exactly as before.

### Step B: Joint AdamW fine-tuning
We then optimize `w`, `mu`, `c_0`, `c_1`, and the smooth positional log-weights `eta_pos` jointly using AdamW with a cosine learning-rate decay:
* Loss = `MSE(y_hat, y)` + L2 penalty on `w` + smoothness penalty `sum((eta_pos[t+1] - eta_pos[t])^2)` forcing $\alpha_t$ to vary smoothly across positions instead of overfitting single bp coordinates.
* Afterward, `self.v` is stored as a **single frozen `(q^l,)` table**, so `.save()` / `.load()` checkpoints are tiny, completely portable between GPU and CPU, and require no custom CUDA code at inference time.

### Step C: Scoring shorter or longer motifs (`score_short_motifs`)
Because `v` expects full $l$-mers (say 11-mers), how do we fairly score a shorter 8-mer flank (`TTCCGGAA`) or a 6-mer methylated core (`CTTCMG`)?
* For each alignment of the $m$-mer inside an $l$-bp box (`delta = l - m`, giving `delta + 1` alignments), we average the site occupancy over **every possible flanking sequence** (all $q^\delta$ of them) and sum over the alignments, above baseline `c_0`.
* This is computed **exactly, for any `delta`**: viewing the occupancy table as an $l$-dimensional cube, "average over all flanks at this alignment" is a mean over the flank axes, so the scores of *all* $q^m$ motifs of one length cost `delta + 1` reductions of the table (3 ms for all 4,096 6-mers at `l = 11`). No flank strings are built and nothing is sampled. Earlier versions sampled 64 random flanks whenever `(delta + 1) · q^delta > 4096`, which for 6-mers at `l = 11` gave a rank correlation of only 0.77 with the exact answer and different scores for a motif and its reverse complement.
* That turns a single $l$-mer model into a scorer for **any length** — even mixed-length lists like `["CTTCMG", "ACTTCMGGT"]`. `BiophysicalPwmBaseline.score_short_motifs` follows the same definition (occupancy averaged over the uncovered PWM positions) and also accepts mixed lengths.
* **Read the scores as relative.** The score is `c_0` plus the contribution of *one* site. A real probe also collects a little non-specific occupancy from every other window, and the fit absorbs that into the probe-level prediction, so `c_0` (the intensity extrapolated to zero occupancy everywhere) lies below the intensity of a real background probe. Short-motif scores, and the `single_site_pred` column of `top_lmers`, therefore sit below the empirical medians of the same motifs (in the bundled demo: about −0.6 predicted against +3.7 observed for the best 8-mer) while ordering them correctly. Compare by rank or correlation, or look at differences between motifs.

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
* We also sort homopolymer-extending edges *last* at every node (`prefer_non_homopolymer=True`). This does **not** reduce the number of runs: a de Bruijn cycle contains every order-$n$ word exactly once, so the words that contain a run are all there (1,296 positions start a run of four or more in any order-7 base-6 cycle). What the ordering changes is where they fall: the runs end up concentrated in about 3% of the sliced probes instead of about 9%, at the cost of slightly more stems (about 0.4% → 1.0% of probes).
* Result at `q=6, order=7, var_len=25`: **`14,734` probes cover 100.00% of all $6^7$ methylated 7-mers and 100.00% of all $6^6$ 6-mers** (3.19× more compact than `47,061`).

### Repairing synthesis & hairpin defects (`design_constrained_mod_upbm_probes`)
Even a clean Eulerian cycle still contains some homopolymers (`>= 4` identical letters, bad for synthesis/incorporation) and **internal reverse-complement stems** (`>= 6 bp` stem separated by a `>= 3 bp` loop, which fold into hairpins and compete with the 3' primer during double-stranding).

`design_constrained_mod_upbm_probes` packs independently seeded base-6 cycles up to your desired chip budget `n_probes` (e.g., `47,061`), then for every defective probe:
1. Tests all single-base substitutions touching the homopolymer or stem in **one vectorized batch**,
2. Keeps only edits that strictly reduce (ideally zero out) total violations,
3. Breaks ties by picking the edit that **replaces the most over-represented canonical 6-mer with the most under-represented 6-mer** across the entire array.

The function re-counts hazards on the finished array instead of trusting the repair loop: if any probe still violates a rule after `max_repair_iters` attempts it raises a `RuntimeWarning`, and `return_report=True` returns the audit of the result.

Two things to know about the result:
* **Repair costs coverage.** Every substitution overwrites up to seven of the 7-mers the cycle had placed there, and nothing puts them back. The 6-mer coverage stays complete, but some valid 7-mers end up on no probe (measured numbers in [docs/HAZARDS.md](docs/HAZARDS.md)). The report lists them as `k7_valid_uncovered_nonpal`.
* **"0% hazards" is a statement about symbols by default.** Runs and stems are judged on the six symbols, so `GWGW` is not a run and `C` pairs only with `G`. On the synthesised strand `W` is a guanine and `M` is a cytosine. [docs/HAZARDS.md](docs/HAZARDS.md) explains the two readings, shows what each leaves behind, and documents the `hazard_identity="chemical"` switch that enforces the chemical one.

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
  * `0 nats` = uniform over every probe that obeys the run and pattern rules.
  * `2–6 nats` (~3–9 bits) = **sweet spot for focused PBM arrays**: plants ~1 motif per probe while preserving rich diversity across all flanking bases and single/double mutants.
  * `12–16 nats` = tightly concentrates on near-consensus sites (higher active fraction, narrower flank spread).
* Once bisection solves $\beta$ for your target $\Delta\mathrm{KL}$, backward-guided ancestral sampling draws 10,000 **exact independent** probes that obey the run and pattern rules in a few seconds (with optional exact GC control via $\mu_{\text{GC}}$ on 4-letter DNA).

This works for **both** 4-letter `Ex-uPBM` (`4^10` graph) **and** 6-letter `Mod-uPBM` (`6^7` graph) inside `design_focused_pbm_probes`. Four limits are worth knowing:
* **What "safe" covers.** $\mathbb{I}_{\text{safe}}$ excludes homopolymer runs longer than `max_homopolymer` and your `forbidden_patterns` (and their reverse complements), inside the variable region **and across its junctions with `clamp_5p` and `clamp_3p + primer_3p`** (a variable region ending in `AA` next to a primer starting `GTC` forms `AAGTC`; on the DNA path that pattern used to slip through in 6% of probes). Hairpin stems are not constrained in focused design, a run inside a fixed flank cannot be removed, and a run longer than `l` cannot be expressed on $l$-mers. The returned `full_probe_run_violation_rate` reports what is left; run `audit_pbm_probes` on the result.
* **Symbols or chemistry.** As in the constrained designer, runs are judged on symbols by default and on chemical bases with `hazard_identity="chemical"` ([docs/HAZARDS.md](docs/HAZARDS.md)).
* **Unreachable targets.** $\Delta\mathrm{KL}$ is bounded: once the distribution has collapsed onto the best allowed sequences, raising $\beta$ adds nothing. Asking for more than that returns the saturated solution with a `RuntimeWarning` and `reached_target=False` instead of silently returning $\beta$ at its search limit.
* **GC control and Markov backgrounds are DNA-only.** `target_gc="auto"` (the default) means 0.5 for `ACGT` and no GC target otherwise. A numeric `target_gc`, or a `p0`, with another alphabet raises an error instead of being ignored (a uniform 6-letter design is two-thirds G/C chemically; the audit reports `chem_gc_frac`).

---

## 7. Practical Rules of Thumb & FAQ

* **Always trim constant primers and clamps before fitting.** Leaving an identical 18–24 bp 3' primer attached to every probe adds zero sequence variation and wastes ~35% of sliding-window compute (and creates false boundary $l$-mers). Use `--trim-5p` / `--trim-3p` in the CLI or slice `df["seq"]` in Python.
* **Which `(l, k)` should I pick?**
  * `q=4` DNA with $\ge 35\text{K}$ probes: `(l=11, k=7)`. Very small libraries (`~9K` probes): `(l=9, k=6)` or `(l=11, k=7)` with stronger `lam` (`300–500`).
  * `q=6` 5mC with `15K–47K` probes: `(l=8, k=5)`. Keep `l <= 8` on base 6 (`6^9 = 10.1M` gets heavy on laptops).
  * `q=8` (`5mC + 5hmC`): `(l=7, k=4)` or `(l=6, k=4)`.
* **Does `audit_pbm_probes` check `GCG` clamps too?** Yes! Homopolymers and internal hairpin stems are checked across the **full probe** (`clamp_5p + var + clamp_3p`), while k-mer coverage statistics are computed strictly inside `[var_start, var_end)` so constant clamps don't artificially inflate coverage counts. The k values are configurable (`kmer_sizes=(6, 7)` by default).
* **What do the audit's hazard keys mean?** Every rate is reported twice: `symbol_*` (runs and stems of the alphabet symbols) and `chem_*` (the same rules on the chemical bases of the synthesised strand, plus per-base run rates such as `chem_G_run_ge4_rate` and `chem_gc_frac`). The unprefixed keys (`homopolymer_violation_rate`, `internal_stem_violation_rate`, `any_violation_rate`) are the symbol-level ones, as before. Keys that name a threshold (`homopolymer_ge4_rate`, `internal_stem_ge6bp_rate`) now always name the threshold actually used: with `max_homopolymer=4` the key is `homopolymer_ge5_rate`.
* **Wait — why are `k6_valid_total_nonpal` slightly smaller than `k6_total_nonpal`?** On a 6-letter alphabet, a few 6-mers themselves contain a 4-bp homopolymer (e.g., `AAAACG`, `MMMMCT`). Banning homopolymers $\ge 4$ intentionally excludes those 288 non-palindromic 6-mers (`23,220 - 288 = 22,932` valid non-palindromic 6-mers). `k6_chem_valid_*` counts the 6-mers that also survive the chemical reading of the rule.
* **Can I pass arrays or tensors instead of strings?** Yes. Integer NumPy arrays and tensors hold digit codes in the order of the model's alphabet: code `i` means `alphabet[i]`, so `0,1,2,3` is `A,C,G,T` for DNA and `0..5` is `A,C,M,W,G,T` for 5mC. This holds on both code paths; the DNA path converts to its internal 2-bit `A,G,C,T` order itself. (Tables are a different matter: `model.v` of a DNA model is indexed in the internal order. `design_focused_pbm_probes` reads a raw `4^l` table in that internal order unless you pass `alphabet="ACGT"`.)
* **Can I use a model on probes of a different length than it was fitted on?** `predict` stretches the fitted positional profile `alpha_pos` to the new number of windows by linear interpolation and now says so with a `RuntimeWarning`. Pass `use_pos_weights=False` to ignore the profile instead.
* **Can I run this on a Mac or CPU-only machine?** Yes — Triton is only imported when available on Linux CUDA GPUs; every function falls back to pure PyTorch on CPU (there is no Apple-GPU/MPS code path: on a Mac the package runs on the CPU). The package is built GPU-first, and the CPU path is practical for everything except large fits. Measured on 4 CPU threads against an NVIDIA A40 (320 steps; 260 for 5mC): `l=7, k=5` 1.6 s; `l=9, k=6` 5 s; 5mC `l=8, k=5` 8 s (0.9 s on the GPU); the default `l=11, k=7` 80–115 s (5 s on the GPU). Array design and auditing run on the CPU in seconds either way.
* **Are checkpoints safe to load?** Checkpoints hold only tensors and plain Python values and are loaded with `torch.load(..., weights_only=True)`, which cannot execute pickled code. Checkpoints written by version 0.1.0 load unchanged and give identical predictions.
