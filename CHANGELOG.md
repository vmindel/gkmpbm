# Changelog

## 0.3.0

Five additions around the experiment itself: composition control in focused design on modified
alphabets, held-out validation with penalty selection, order-ready chip assembly and vendor export,
scanner readers with slide normalization, and interpretation tables and figures. Existing calls are
unchanged, with one deliberate exception listed under *Changed*; `0.1.0`–`0.2.2` checkpoints load
and predict as before.

### Added

* **Chemical G+C and modified-base density targets on any alphabet.** `design_focused_pbm_probes`
  accepts a numeric `target_gc` on non-DNA alphabets (chemical G+C: `C`, `M`, `W`, `G` on `ACMWGT`)
  and new `target_mod_frac` / `mod_symbols` (`--gc`, `--mod-frac`, `--mod-symbols` in
  `gkmpbm design-focused`). Each target adds one Lagrange multiplier to the flat de Bruijn sampler,
  solved jointly with `beta`, so the expected composition of the variable region equals the target
  and `target_excess_kl_nats` is measured from the composition-matched background. The calibration
  result gains `mu_gc`, `mu_mod`, `expected_gc`, `expected_mod_frac`, `realized_gc_frac`,
  `realized_mod_frac`, `reached_composition_targets`, `composition_kl_nats` (and `target_gc`,
  `realized_gc_frac`, `composition_kl_nats`, `reached_composition_targets` on the 4-letter DNA path
  too). Lower level:
  `calibrate_qary_boltzmann_tilt(sym_features=, sym_targets=)`, `sym_bias=` in
  `qary_debruijn_moments` (exported at top level) / `qary_debruijn_boltzmann_sample`, and `sym_counts` (expected symbol
  counts) in the moments. `audit_pbm_probes` reports `mod_frac` / `mod_frac_var`; new
  `resolve_mod_symbols`. Measured (10,000 probes, 25 bp, `GCG` clamps, chemical runs, 4 nats,
  random `6^8` table): 64.7% G+C / 32.5% modified without targets, 50.0% / 15.1% with
  `target_gc=0.50, target_mod_frac=0.15`; 1.5 s instead of 0.65 s on an A40, 12 s instead of 6 s
  on 4 CPU threads.
* **Held-out validation and penalty selection.** `fit(..., val_frac=, val_seed=)` on
  `OccupancyGkmModel` and `fit_ridge(..., val_frac=, val_seed=)` on `QaryPrimalGkmModel` (as well as
  `PrimalGkmModel.fit_ridge` and `BiophysicalPwmBaseline.fit`) add
  held-out `val_r`, `val_rho`, `val_top_precision`, `val_kmer_median_r`, `val_kmer_median_rho`,
  `val_mse` to the fit result. New `fit_cv` (single split or K folds, `lam` as a value, a list or
  `"auto"`, `select_by`, `refit`, `fit_seed`, out-of-fold predictions aligned to a common scale) for all four model classes, plus
  `evaluate_pbm_model`, `pbm_fit_metrics`, `kmer_median_table`, `DEFAULT_LAM_GRIDS`,
  `FIT_SELECT_METRICS`. Identical sequences and reverse-complement twins (on double-stranded models) never straddle a split. CLI: `gkmpbm fit --val-frac`,
  `--cv-folds`, `--lam auto`, `--lam-grid`, `--select-by`, `--no-refit`, `--val-seed`, `--kmer-k`.
* **Chip assembly and order export.** `assemble_chip` (replicates under unique IDs, generated or
  supplied negative and positive controls, exact filling of an Agilent format or any feature count,
  random or blocked layout, optional `stem_len`/`min_loop`/`forbidden_patterns` filtering for controls) and `export_order` (`vendor="agilent"`, `"idt"`, `"pool"`,
  `"generic"`; `strands="top"`, `"both"`, `"hairpin"`; vendor-sequence deduplication), with `AGILENT_FORMATS`, `IDT_MOD_CODES`,
  `ORDER_VENDORS`, `to_vendor_sequence` (all exported from `gkmpbm`). CLI: `gkmpbm export-order`.
* **Scanner readers and slide normalization.** `read_gpr`, `read_agilent_fe`, `read_scan`, and
  `normalize_pbm_slide` (local background, flagged and saturated spots, DNA-channel normalization
  by trinucleotide regression or plain ratio, 2-D median detrending, per-block processing, median
  over replicate spots, a QC summary). CLI: `gkmpbm read-scan`.
* **Interpretation and figures.** `ism`, `modification_scan`, `energy_matrix`
  (ΔΔG in kT for the occupancy model and the PWM baseline, signal change for the linear models),
  and, with matplotlib, `plot_energy_logo`, `plot_ism_heatmap`, `plot_modification_scan`,
  `plot_fit_diagnostics` (`gkmpbm.plotting`). CLI: `gkmpbm ism` (`--mod-scan`, `--plot`, `--logo`)
  and `gkmpbm fit --diagnostics-plot`. New optional dependency group `plot` (`matplotlib>=3.5`,
  also added to `dev`); the package imports without it.
* `examples/04_wetlab_last_mile.py` runs all of the above on simulated data.

### Changed

* **A numeric `target_gc` on a non-DNA alphabet is now honoured instead of refused.** Up to 0.2.2
  it raised `ValueError("GC targeting ...")`; it now targets chemical G+C (and still raises, with a
  message naming `chem_map`, on a custom alphabet whose chemical bases are unknown). The default
  `target_gc="auto"` is unchanged: 0.5 for `ACGT`, no target otherwise. `p0` remains DNA-only.
* `gkmpbm fit --lam` accepts `auto` in addition to a number.

### Known limits

* The scanner readers and `normalize_pbm_slide` were tested on simulated files written in the
  GenePix and Feature Extraction layouts, not on real scans, and have not been compared with the
  Universal PBM Analysis Suite.
* `AGILENT_FORMATS[...]["user_features"]` are defaults for custom gene-expression designs; check
  them against the count your design tool shows and override with `n_features`.
* `IDT_MOD_CODES` covers 5-methyl-dC and 5-hydroxymethyl-dC; other modifications need `mod_codes`.
  Vendor order templates (IDT oPools, Twist) are not reproduced: `vendor="pool"` writes the two
  generic columns.
* Composition targets are met in expectation over the variable region, not per probe, and not by
  the universal or constrained designers.

## 0.2.2

Adds optional pre-fit response transformation and outlier-clipping knobs, focused-design hairpin-stem
filtering and deduplication, uniqueness/pattern auditing, and stricter chip-design input guards.
Default arguments remain unchanged (`y_transform="none"`, `stem_len=None`, `unique=False`), so
existing fits and `0.1.0`–`0.2.1` checkpoints reproduce identically.

### Added

* **Pre-fit response transformations and quantile clipping.** Exported `RESPONSE_TRANSFORMS`
  (`"none"`, `"asinh"`, `"log1p"`, `"log"`, `"log2"`, `"shifted_log"`, `"sqrt"`, `"rank_normal"`),
  `transform_response`, and `inverse_transform_response`. Added `y_transform`, `y_clip_quantiles`,
  and `asinh_cofactor` to `OccupancyGkmModel.fit`, `QaryPrimalGkmModel.fit_ridge`,
  `PrimalGkmModel.fit_ridge`, and `BiophysicalPwmBaseline.fit`, plus `predict(..., inverse_transform=False)`.
  Metadata (`y_transform_meta`, plain Python types only) is persisted in `.save()` / `.load()`
  checkpoints under `weights_only=True`. Added `--y-transform`, `--y-clip-quantiles`, and
  `--asinh-cofactor` to `gkmpbm fit` (writing `y_transformed` and `pred_raw` columns to
  `--out-preds` when a transform or clip is active). On real Afek arrays (80/20 split, A40 GPU),
  `y_transform="shifted_log"` / `"asinh"` boosted probe-level Spearman from `0.291 → 0.499–0.508`
  on ETS1 `Ex-uPBM` (`GSM9039581`) and `0.158 → 0.229–0.237` on ETS1 `Mod-uPBM` (`GSM9039575`),
  while `y_clip_quantiles=(0.0, 0.999)` alone lifted ETS1 `Mod-uPBM` `6`-mer Pearson from
  `0.543 → 0.644`.
* **Focused-design stem filtering and deduplication.** Added optional `stem_len`, `min_loop`,
  `unique`, and `max_resample_rounds` to `design_focused_pbm_probes` (and `--stem-len`, `--min-loop`,
  `--unique` to `gkmpbm design-focused`). Uses calibrated batch rejection sampling (keeping the exact
  `0.2.1` single-draw path when `stem_len=None` and `unique=False`) and fails fast if fixed flanks
  alone already form a stem `>= stem_len`.
* **Uniqueness and forbidden-pattern auditing.** `audit_pbm_probes` now always reports
  `n_unique_probes`, `unique_probe_frac`, `duplicate_probe_rate`, and `n_unique_var_ds` (canonical
  double-stranded variable-region uniqueness), and accepts optional `forbidden_patterns`
  (`--forbid-pattern` in `gkmpbm audit`) reporting `forbidden_pattern_violation_rate`.
* **Cycle sizing helper and truncation metadata.** Added `universal_probes_per_cycle(q, order, var_len)`
  and `require_full_cycle: bool = False` (`--require-full-cycle` in `gkmpbm design-universal`).
  Constrained-design reports and CLI JSON now include `cycle_probes_1x` and
  `truncated_below_1x_cycle`.

### Fixed

* **Disabling hazard checks and input validation.** `max_homopolymer=None` and `stem_len=None` now
  cleanly disable either check in `design_constrained_mod_upbm_probes` and `audit_pbm_probes`
  (CLI accepts `-1` for `--max-homopolymer` and `0`/`-1` for `--stem-len`), while values `<= 0`
  raise `ValueError` in Python. Added `var_len >= order`, `order >= 2`, `n_probes > 0` (focused),
  and flank-alphabet validation (`slice_debruijn_to_probes` and `design_constrained_mod_upbm_probes`)
  so invalid calls fail cleanly instead of raising `ZeroDivisionError` or broadcast errors.

### Tests

* Added `tests/test_release_022.py` (8 tests; 55 → 63 total).

## 0.2.1

Follow-up release addressing issues found during the post-0.2.0 re-review.

### Fixed

* **Constrained design and CLI `--primer-3p`.** `design_constrained_mod_upbm_probes` now accepts
  `primer_3p` and includes `clamp_3p + primer_3p` *before* repair, and `gkmpbm design-universal
  --mode constrained --primer-3p` passes it through instead of appending it afterwards. Runs across
  the primer junction and stems pairing the variable region with the primer are now repaired. Repair
  targets only hazards that touch the variable region; the post-repair check and report still cover
  the full probe (so hazards wholly inside fixed flanks/primer are reported without scrambling the
  variable region). Also rejects `n_probes <= 0`.
* **`ChemIdentity.is_identity` and custom `chem_map` on `ACGT`.** `is_identity` now checks
  `lut == [0..q-1]` and `symbols == alphabet` rather than just `self.q == q`, fixing mislabelled
  per-base run rates and `chem_gc_frac` in `audit_pbm_probes` for permuted/renamed alphabets such as
  `"ATCG"`. Dict `chem_map` values must be single characters. In `design_focused_pbm_probes`, a
  non-identity `chem_map` on `ACGT` with `hazard_identity="chemical"` now compiles its forbidden
  bitset via `pack_forbidden_mask` (with a `qary` fallback for `l < 3` when `p0` and `target_gc` are
  unset) instead of ignoring `chem_map`.
* **`flat_debruijn_viterbi` with `forbidden_init_states`.** Under the default
  `pure_v_objective=True`, rebuilding `init_w` now preserves `-inf` entries already placed by
  `forb_mask` and `forbidden_init_states`.
* **Multi-GPU Triton launch and `normalize_sv=True` in `load_lsgkm_model`.** Wrapped
  `_lsgkm_eval_kernel[grid](...)` in `with torch.cuda.device(dev):`, matching the other Triton
  launches, and replaced `np.vectorize(int.bit_count)(neq)` (which raised `TypeError` on
  `numpy.int32` arrays) with a vectorized integer bit-shift sum.
* **Consistent integer inputs and validation across remaining APIs.**
  * `PrimalGkmModel` (`fit_ridge`, `fit_logistic`, `predict`) and `AdditiveLmerOracle` flanks now
    accept NumPy arrays and tensors in alphabet (`ACGT`) digit order with dtype/rank/range checks
    (converting internally to 2-bit `AGCT`), matching `OccupancyGkmModel` and `QaryPrimalGkmModel`.
    `fit_logistic` also validates `len(y_bin) == N`.
  * `BiophysicalPwmBaseline` (`_to_onehot`, `fit`, `predict`) accepts `torch.Tensor`, `np.ndarray`
    and strings via `_as_digit_tensor`, checks `n_restarts >= 1`, `seq_len >= motif_len`, and
    `len(y) == n_seq`.
  * `_as_digit_tensor` rejects complex tensors and ranks other than 1D/2D.
  * `compute_ds_kmer_medians` validates `len(y) == len(seqs)` and `1 <= k <= seq_len` instead of
    silently slicing `y[:len(seqs)]`.
  * `OccupancyGkmModel.fit` and `BiophysicalPwmBaseline.fit` pass `T_max=max(int(n_steps), 1)` to
    `CosineAnnealingLR`.
* **Flank junctions with distal non-alphabet linkers.** `build_qary_forbidden_mask` now takes the
  longest valid alphabet suffix/prefix within `l - 1` bases of each junction instead of disabling
  junction checks if a non-alphabet character appears further out.
* **Projector caches.** `_SHIFT_PROJECTORS` now uses weak references so CUDA `kept_shifts` tensors
  are released when models are garbage-collected; `_MASK_PROJECTORS` was removed in favour of the
  value-keyed `get_projector` cache so in-place edits to a `masks` list cannot return stale entries.
* **Example & docs.** `examples/03_design_custom_pbm_arrays.py` now reports `k6_chem_valid_*` /
  `k7_chem_valid_*` for the `hazard_identity="chemical"` run instead of `k6_valid_*` / `k7_valid_*`.
  Clarified the `standardize_y=False` wording below and in `TECHNICAL.md`.

### Tests

* Added `tests/test_review_021.py` (10 tests; 45 → 55 total), covering all fixes above plus
  `load_lsgkm_model`, `AdditiveLmerOracle`, `fit_markov_background`, `build_central_pos_weights`,
  `build_cooperative_zone_weights`, and multi-zone DP/sampling/Viterbi.

## 0.2.0

A review-driven release: fitting no longer depends on the units of the response, array design
checks hazards across flank junctions and can judge them on chemical bases, short-motif scoring is
exact, and the GPU path is faster and lighter. Checkpoints written by 0.1.0 load unchanged and give
identical predictions.

Unless stated otherwise, numbers below were measured with the package's own synthetic generators
on an NVIDIA A40 and on 4 CPU threads. They show that the code does what it says. A check on the
real ETS1 and EGR1 arrays is summarised under "Checked on real data" and in the README.

### Changes that alter results or defaults — read these first

1. **`OccupancyGkmModel.fit` standardises the response** (`standardize_y=True`). The fit is done on
   `(y − mean) / sd`; `c0` and `c1` are converted back and stored in your units.
   * Before: the same data in different units gave different models (held-out r at `l=11, k=7`:
     0.962 for `y`, 0.684 for `1000·y + 500`, 0.856 for `y / 100`).
   * Now: 0.965 for all three. `lam` has one meaning whatever the units; the default 200 was within
     0.005 of the best value in a sweep from 50 to 800.
   * Fits of data that happened to be on a unit scale change slightly (0.962 → 0.965 above).
   * To reproduce an earlier fit closely: `standardize_y=False` (and `warm_start_ridge=False` for
     non-DNA alphabets). On CPU, 5mC fits match 0.1.0 to float32 rounding (`~5e-7`); DNA fits agree
     closely (`r = 0.999999`, within `~0.5%` of response sd), because the new projector changes
     float32 summation order while Adam's un-floored `eps=1e-8` is left active.
2. **The ridge warm start is on for every alphabet** (`warm_start_ridge=None`). It used to be
   skipped for non-DNA alphabets.
   * 5mC demo data, `l=8, k=5`: held-out r 0.904 → 0.940 (plain linear ridge: 0.924).
   * Side effect for non-DNA models: `c0` is now the intercept at zero occupancy rather than
     roughly the background level, as it always was on the DNA path. `score_short_motifs` and the
     `single_site_pred` column of `top_lmers` therefore sit on a lower absolute level than in
     0.1.0. Compare them with empirical medians by rank or correlation, not by level.
3. **`score_short_motifs` is exact for every motif length.** 0.1.0 sampled 64 random flanks
   whenever `(l − m + 1) · q^(l − m) > 4096`; for 6-mers at `l=11` that had a rank correlation of
   0.77 with the exact answer and gave a motif and its reverse complement different scores. Scores
   in that regime change; scores that were already exact are unchanged (to 2e-7).
4. **Integer inputs are digit codes in alphabet order on both code paths**: `0,1,2,3 = A,C,G,T`.
   On the DNA path 0.1.0 rejected NumPy arrays with an `AttributeError` and silently read integer
   tensors in its internal `A,G,C,T` order, so a tensor and the strings it encoded gave unrelated
   predictions (r = 0.05). Strings are unaffected. Out-of-range codes and non-integer arrays now
   raise.
5. **`design_focused_pbm_probes`**
   * The DNA path now excludes runs and forbidden patterns that form across the junction with
     `clamp_5p` and `clamp_3p + primer_3p` (the base-q path already did). With flanks and rules
     set, the same seed gives different probes than 0.1.0.
   * A raw `4^l` table passed with `alphabet="ACGT"` is read in ACGT order. Without `alphabet` it
     is read in the internal order of `model.v`, as before.
   * `target_gc` defaults to `"auto"`: 0.5 for `ACGT` (as before), none otherwise. A numeric
     `target_gc` or a `p0` with a non-DNA alphabet now raises instead of being ignored.
   * An unreachable `target_excess_kl_nats` returns the saturated solution with a `RuntimeWarning`
     and `reached_target=False` instead of silently returning β at its search limit.
6. **`audit_pbm_probes` keys.** Keys that name a threshold are named after the threshold actually
   used: with `max_homopolymer=4` the key is `homopolymer_ge5_rate`, not `homopolymer_ge4_rate`.
   With the default thresholds every 0.1.0 key is still present with the same value.
7. **`BiophysicalPwmBaseline.fit`** calibrates on a random subsample instead of the first 16,384
   rows, and standardises the response.
8. **Projection routing.** At `l ≥ 11` the adjoint projection uses the new shared-partial-sum
   projector instead of the Triton kernel. Results agree to float32 rounding.
9. **Packaging.** Version 0.2.0; `license = "MIT"` (PEP 639), which needs `setuptools >= 77` to
   build; explicit `MANIFEST.in` (the 3 MB walkthrough PDF stays in the repository, not in the
   source distribution).

### Added

* **Chemical-identity hazard rules** ([docs/HAZARDS.md](docs/HAZARDS.md)).
  * `hazard_identity="symbol" | "chemical"` and `chem_map` on
    `design_constrained_mod_upbm_probes`, `design_focused_pbm_probes` and
    `build_qary_forbidden_mask`. The default is `"symbol"`: existing designs are unchanged.
  * `audit_pbm_probes` reports both readings (`symbol_*`, `chem_*`, per-base run rates,
    `chem_gc_frac`, `chem_gc_frac_var`) and coverage of the k-mers each rule allows
    (`k{K}_valid_*`, `k{K}_chem_valid_*`) for any `kmer_sizes`.
  * `design_constrained_mod_upbm_probes(..., max_repair_iters=12, return_report=True)`: the
    function re-counts hazards on the finished array, warns if any remain, and can return the
    audit.
  * `ChemIdentity`, `resolve_chem_identity`, `DEFAULT_CHEM_MAPS`, `HAZARD_IDENTITIES`.
  * CLI: `--hazard-identity`, `--chem-map`, `--max-repair-iters`, `audit --kmer-sizes`.
* **Explicit template sets on both code paths**: `basis_mode="gkm" | "left_anchored" |
  "full_span"`. The legacy `"span_anchored"` keeps its historical meaning on each path
  (`left_anchored` for DNA, `full_span` for base-q); models and checkpoints record the explicit
  name. CLI: `fit --basis-mode`.
* **`gkmpbm.projection`**: `SubsetSumProjector`, an exact forward/adjoint pair for any alphabet,
  device and float type, and `short_motif_marginals`.
* **`fit` returns** `train_mse`, `train_r` (full training set, final parameters), `y_center`,
  `y_scale` next to `final_mse` (last mini-batch).
* **`load_checkpoint`**: checkpoints are read with `torch.load(..., weights_only=True)`. Every
  `load` accepts a path or an already-loaded dict.
* **Warnings instead of silence**: unreachable KL target, `predict` on a probe length other than
  the fitted one (positional profile interpolated), repair that did not converge, runs left in a
  focused design by fixed flanks (`full_probe_run_violation_rate`).
* **CLI**: `fit --no-standardize-y`; `fit --lam` defaults per model type (200 occupancy, 10,000
  linear) and says so; `design-focused --gc` defaults to automatic.
* **Tests**: 5 → 45, covering projections against brute force, the Triton route against the
  projector, unit invariance with a control, input conventions, exact short-motif scores, both
  dynamic programs and samplers against brute force including junctions, hazard rules at both
  levels, checkpoints from 0.1.0, and the CLI.

### Fixed

* Dependence of the fit on the units of `y` (item 1 above).
* Hazards formed across flank junctions in DNA focused design: 642 of 200,000 probes had a run of
  five across the variable-region/primer junction and 12,321 contained a forbidden pattern formed
  there; both are now 0.
* Triton kernels were launched on PyTorch's current CUDA device rather than the tensors' device;
  every launch is now wrapped in `torch.cuda.device(...)`, so `device="cuda:1"` is safe.
* `predict` silently interpolated the positional profile for other probe lengths.
* `audit_pbm_probes` built an `n_probes × n_pairs × stem_len` comparison in one piece; it is now
  chunked (206,000 probes audited in 0.7–1.8 s).
* `BiophysicalPwmBaseline`: calibration on the first rows of a possibly sorted file;
  `score_short_motifs` rejected mixed-length motif lists.
* `load_lsgkm_model` docstring described kernels the code rejects.
* Examples split train/test at random instead of first 80% / last 20%.
* Documentation: no Apple-GPU code path exists (CPU only on a Mac); "0% hazards" is a symbol-level
  statement by default; cycles are independently seeded, not orthogonal; edge ordering concentrates
  homopolymer runs into fewer probes but cannot remove them.

### Performance (NVIDIA A40 unless noted)

* Fit at `l=11, k=7` on 32,000 × 36 bp, 320 steps: 14.5 s → 5.2 s. Peak GPU memory of the fit:
  0.23 GiB.
* Fit at `l=12, k=8` on the same data: 18.9 s, 1.2 GiB (the adjoint alone took 169 ms per step with
  the Triton kernel, 13 ms with the projector).
* CPU fit (4 threads), 3,200 × 36 bp, 320 steps: `l=7, k=5` about 250 s → 1.6 s; `l=9, k=6` 5.0 s;
  `l=11, k=7` 80–115 s (5.2 s on the GPU). 5mC at `l=8, k=5`, 4,800 probes: 7.7 s on CPU, 0.9 s on
  the GPU.
* `encode_seqs` on 500,000 × 60 bp: 3.0 s → 0.10 s.
* l-mer packing of 500,000 × 60 bp at `l=11`: peak 2.24 GiB → 0.12 GiB for a 0.09 GiB table.
* Scores of all 4,096 6-mers from an `l=11` model: 3–6 ms.
* Focused DNA design, 10,000 probes at `l=11`: 5.6 s → 4.2 s with a GC target, 2.9 s → 2.1 s
  without.

### Reproducibility

* CPU fits are bit-reproducible, and the same data in different units agree to 0.002% of the
  response standard deviation.
* GPU fits are not bit-identical (scatter-adds accumulate in a different order on every run), but
  four repeated fits agree to 0.003% of the response sd or better in every setting tested, from
  1,000-probe test fits to `l=11, k=7` with 32,000 probes, and give the same held-out correlation
  as the CPU to four decimals.
* This needed a fix found while testing the unit invariance: the warm start leaves `c0` and `c1`
  at their least-squares optimum, so their first gradients are rounding noise, and Adam's first
  step (size `lr` whatever the gradient) turned that noise into a coin flip. Repeated GPU fits, and
  fits of the same data in other units, differed by up to 2.6% of the response sd for small fits.
  Adam's denominator is now floored at `1e-3` for these two parameters when the response is
  standardised; accuracy is unchanged to four decimals, and `standardize_y=False` uses the
  optimiser exactly as before.

### Checked on real data

README recipes on the Afek *et al.* arrays, same random 80/20 probe split for both versions,
held-out Pearson r (0.1.0 → 0.2.0):

* ETS1 Ex-uPBM, 412,710 probes: 0.644 → 0.645; with the response rescaled to `1000·y + 500`:
  0.250 → 0.644.
* EGR1 Ex-uPBM, 412,710 probes: 0.785 → 0.785; rescaled: 0.425 → 0.785.
* EGR1 Mod-uPBM, 47,061 probes: 0.620 → 0.637 (linear ridge 0.597).
* ETS1 Mod-uPBM, 47,061 probes: 0.153 → 0.156 (linear ridge 0.142); weak for every model.
* Fit time at 412,710 probes: 6.9–10.3 s → 3.5–5.9 s.

### Not changed

* The model, the loss and the default hyper-parameters (`lam`, `lr`, `n_steps`, `l`, `k`).
* The default hazard reading (`"symbol"`) and the default template set (`"span_anchored"`).
* Focused design still does not constrain hairpin stems.
* The checkpoint format: 0.1.0 checkpoints load, and 0.2.0 checkpoints only add the explicit basis
  name.
