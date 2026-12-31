# Synthesis and hairpin hazards: what is checked, on what, and how to choose

This page collects everything `gkmpbm` does about probe hazards in one place: the rules, the two
ways of reading them on a modified-base alphabet, the switch that selects one, what each tool
enforces, the numbers measured for both choices, and what is not covered at all.

The short version:

* A **hazard** is a homopolymer run that is too long, or two stretches of one probe that can pair
  into a hairpin stem.
* On a modified-base alphabet such as `ACMWGT` there are two ways to decide what "the same base"
  and "a complementary base" mean: by **symbol** or by **chemical base**. They give very different
  answers (0% against 35% of probes for the same array).
* The designers enforce the symbol reading by default, exactly as before. Pass
  `hazard_identity="chemical"` to enforce the chemical reading.
* `audit_pbm_probes` always reports **both**, so any array can be judged either way.

---

## 1. The rules

* **Run rule.** No run of identical bases longer than `max_homopolymer`. With the default
  `max_homopolymer=3`, a run of four or more is a violation.
* **Stem rule.** A probe violates when it contains two windows of `stem_len` bases (default 6)
  that are reverse complements of each other and are separated by at least `min_loop` bases
  (default 3). Such a probe can fold back on itself while it is still single-stranded and compete
  with the primer during double-stranding.
* **Forbidden patterns** (focused design only). Literal words you list, plus their reverse
  complements, e.g. primer seeds or restriction sites.

Runs and stems are always judged on the **full probe**: 5' clamp, variable region, 3' clamp and
primer. Runs and patterns formed across a junction (a variable region ending in `AA` next to a
primer starting `GTC` forms `AAGTC`) count.

## 2. Two readings: symbol and chemical

`ACMWGT` describes the **duplex**: `M` is 5-methylcytosine on the read strand and `W` is a guanine
whose partner on the other strand is 5-methylcytosine. On the synthesised oligo itself:

```text
Symbol:          A   C   M   W   G   T
Chemical base:   A   C   C   G   G   T      (M is a cytosine, W is a guanine)
```

* **Symbol reading** (`hazard_identity="symbol"`, the default). Two positions hold "the same base"
  only if they hold the same symbol, and `C` pairs only with `G`, `M` only with `W`.
  `GWGW` is not a run. `AMCGTA` can form a stem only with `TACGWT`.
* **Chemical reading** (`hazard_identity="chemical"`). Symbols are first mapped to their chemical
  base. `GWGW` is four guanines in a row. Any cytosine (`C` or `M`) pairs with any guanine (`G` or
  `W`), so `AMCGTA` can form a stem with eight different partners (`TACGGT`, `TAMWGT`, ...).

The chemical reading is strictly stronger: every symbol-level run or stem is also a chemical-level
one. An array that passes the chemical rule passes the symbol rule too.

Which reading is right depends on what the rule is protecting against:

* **Hairpins.** Base pairing does not depend on the methyl group, so the chemical reading is the
  physical one.
* **Guanine runs** (synthesis yield, G-quadruplex formation). These are properties of the guanine
  base, so again the chemical reading.
* **Runs of the modified base itself** (several modified-phosphoramidite couplings in a row). This
  is what the symbol reading captures, and the chemical reading includes it.

This rests on the alphabet definition above: `W` is an ordinary guanine on the synthesised strand.
If your chemistry is different, pass your own map (section 5).

## 3. What each tool does

* **`audit_pbm_probes`** — reports runs and stems at **both** levels for any probe list, plus
  k-mer coverage. It changes nothing. Run it on every array before ordering.
* **`design_constrained_mod_upbm_probes`** — builds a universal array and **repairs** runs and
  stems by single-base substitutions. It enforces the reading selected by `hazard_identity`,
  re-counts hazards on the finished array, and warns if any remain.
* **`design_focused_pbm_probes`** — samples a focused array in which runs and forbidden patterns
  are **impossible by construction**, including across flank junctions. `hazard_identity` selects
  the reading of the run and stem rules. Forbidden patterns are always literal. Internal stems are
  unfiltered by default (`stem_len=None`); pass `stem_len=6` (and optionally `unique=True`) to
  reject stems and duplicate probes via calibrated batch rejection sampling.
* **`generate_qary_eulerian_debruijn` + `slice_debruijn_to_probes`** — the raw 1× array. No hazard
  handling. A de Bruijn cycle contains every word once, so every run-containing word is present;
  `prefer_non_homopolymer=True` only concentrates them into fewer probes (about 3% instead of 9%).

## 4. The switch

Python:

```python
from gkmpbm import audit_pbm_probes, design_constrained_mod_upbm_probes, design_focused_pbm_probes

# Universal array, chemical rule, with the audit of the result
probes, report = design_constrained_mod_upbm_probes(
    n_probes=47061, var_len=25, order=7, seed=42,
    max_homopolymer=3, stem_len=6, min_loop=3,
    hazard_identity="chemical",      # "symbol" (default) or "chemical"
    max_repair_iters=12,             # repair attempts per probe; a warning is raised if it is not enough
    return_report=True,              # also return the audit of the finished array
)
print(report["symbol_any_violation_rate"], report["chem_any_violation_rate"])
print(report["k7_chem_valid_uncovered_nonpal"], "designable 7-mers ended up on no probe")

# Focused array, chemical rule for runs
focused, cal = design_focused_pbm_probes(
    pilot_model, n_probes=10_000, var_len=25, target_excess_kl_nats=4.0,
    max_homopolymer=3, clamp_5p="GCG", clamp_3p="GCG", hazard_identity="chemical",
)

# Judge any existing array both ways
stats = audit_pbm_probes(probes, var_start=3, var_end=28, max_homopolymer=3, stem_len=6)
```

Command line:

```bash
gkmpbm design-universal --mode constrained --alphabet ACMWGT --n-probes 47061 \
    --hazard-identity chemical --max-repair-iters 12 --out mod_47k_chem.csv
gkmpbm design-focused --model ets1_mod.pt --n-probes 10000 --var-len 25 --kl-nats 4.0 \
    --clamp-5p GCG --clamp-3p GCG --hazard-identity chemical --out focused_mod_chem.csv
gkmpbm audit --input mod_47k_chem.csv --alphabet ACMWGT --var-start 3 --var-end 28 --kmer-sizes 6,7
```

The same threshold (`max_homopolymer`, `stem_len`, `min_loop`) applies at whichever reading you
select. There is one threshold per call, not one per reading.

## 5. Other alphabets: `chem_map`

The chemical identity is built in for `ACGT` (identity) and `ACMWGT` (`ACCGGT`). For any other
alphabet, say which chemical base each symbol is, as a string aligned with the alphabet or a dict:

```python
# 6mA duplex alphabet: Y = 6mA, Z = T opposite 6mA
audit_pbm_probes(probes, alphabet="ACGTYZ", comp=(3, 2, 1, 0, 5, 4), chem_map="ACGTAT")

# 5mC + 5hmC: M/W for 5mC, H/J for 5hmC
design_constrained_mod_upbm_probes(
    n_probes=20000, alphabet="ACMHJWGT", comp=(7, 6, 5, 4, 3, 2, 1, 0),
    hazard_identity="chemical", chem_map="ACCCGGGT",
)
```

The map must be consistent with the complement (if `M` is a cytosine, its partner `W` must map to
the partner of cytosine); an inconsistent map is rejected. Without a map for an unknown alphabet
the audit reports the symbol level only, and `hazard_identity="chemical"` raises an error that asks
for one. `--chem-map` does the same on the command line.

## 6. What the audit reports

`audit_pbm_probes` returns a flat dict. Hazard keys (rates are fractions of probes):

* `symbol_homopolymer_violation_rate`, `symbol_internal_stem_violation_rate`,
  `symbol_any_violation_rate`, `symbol_max_run` — the symbol reading.
* `chem_homopolymer_violation_rate`, `chem_internal_stem_violation_rate`,
  `chem_any_violation_rate`, `chem_max_run` — the chemical reading.
* `chem_G_run_ge4_rate`, `chem_C_run_ge4_rate`, ... — probes with a run of that chemical base
  (the number in the name is `max_homopolymer + 1`).
* `chem_gc_frac` (full probe) and `chem_gc_frac_var` (variable region) — chemical G+C content.
* `chem_map` — the map that was used.
* `homopolymer_violation_rate`, `internal_stem_violation_rate`, `any_violation_rate` — unchanged
  from earlier versions; these are the symbol-level rates.
* `homopolymer_ge4_rate`, `internal_stem_ge6bp_rate` — symbol-level, named after the thresholds
  actually used (`homopolymer_ge5_rate` when `max_homopolymer=4`).

Coverage keys, for every k in `kmer_sizes` (default 6 and 7), counted on the variable region and
on reverse-complement pairs:

* `k7_total_nonpal`, `k7_covered_nonpal`, `k7_coverage_frac`, `k7_nonpal_min`, `_median`, ... —
  all non-palindromic 7-mers.
* `k7_valid_total_nonpal`, `k7_valid_covered_nonpal`, `k7_valid_uncovered_nonpal`,
  `k7_valid_coverage_frac`, `k7_valid_nonpal_min` — 7-mers that contain no symbol-level run, i.e.
  the ones a symbol-rule design is allowed to contain.
* `k7_chem_valid_*` — the same for 7-mers with no chemical-level run, i.e. the ones a
  chemical-rule design is allowed to contain.

## 7. What each choice costs: measured

Universal 5mC array, 47,061 probes, 25-bp variable region, order 7, `GCG` clamps,
`max_homopolymer=3`, `stem_len=6`, `min_loop=3`, `seed=42`. All rates are percentages of probes.

| | Unrepaired 1× cycle (14,734 probes) | Symbol rule (default) | Chemical rule |
|---|---:|---:|---:|
| Probes repaired | – | 1,741 | 17,124 |
| Symbol level: run ≥ 4 | 3.07% | 0.00% | 0.00% |
| Symbol level: stem ≥ 6 bp | 1.01% | 0.00% | 0.00% |
| Chemical level: run ≥ 4 | 31.23% | 28.98% | 0.00% |
| Chemical level: G-run ≥ 4 | – | 17.81% | 0.00% |
| Chemical level: C-run ≥ 4 | – | 14.47% | 0.00% |
| Chemical level: stem ≥ 6 bp | 10.21% | 8.93% | 0.00% |
| Chemical level: any hazard | 37.48% | 35.04% | 0.00% |
| Longest chemical run in any probe | – | 15 | 3 |
| Chemical G+C, full probe | – | 73.1% | 72.5% |
| 6-mers the rule allows, on no probe | – | 0 of 22,932 | 0 of 21,780 |
| Lowest probe count of an allowed 6-mer | – | 27 | 24 |
| 7-mers the rule allows, on no probe | – | 190 of 137,700 | 178 of 128,844 |
| Design time (CPU) | – | 4–6 s | 12–17 s |

The same comparison at the 1× budget of 14,734 probes: 574 probes repaired under the symbol rule
and 5,523 under the chemical rule; allowed 7-mers on no probe 582 of 137,700 and 1,195 of 128,844;
every allowed 6-mer still covered (lowest count 7 and 6).

Reading the numbers:

* **The default "0%" is a symbol-level statement.** After symbol-level repair, 35% of probes still
  carry a chemical-level hazard: 18% have four or more guanines in a row, 9% can form a 6-bp stem,
  and the longest run of a single chemical base is 15. Symbol-level repair barely changes the
  chemical rates of the unrepaired cycle (37% → 35%).
* **The chemical rule removes all of it**, at both levels, within the default 12 repair attempts.
  It rewrites about ten times more probes (17,124 instead of 1,741; 36% of the array).
* **Coverage of what remains designable is almost untouched.** Every allowed 6-mer is still on at
  least 24 probes, and 178 allowed 7-mers are missing instead of 190.
* **The real price is the set of sequences you can no longer measure.** With
  `max_homopolymer=3` the chemical rule forbids every word of four G-class symbols (`GGGG`, `GWGG`,
  `WWGW`, ... 16 words) and four C-class symbols (16 words), not just `GGGG`, `WWWW`, `CCCC`,
  `MMMM`. That removes 8,856 of the 137,700 otherwise allowed 7-mers (6.4%) and 1,152 of the 22,932
  6-mers (5.0%): every site with four consecutive guanines, or four consecutive cytosines, on one
  strand, in any mixture of methylation states. If such sites matter for your factor, raise
  `max_homopolymer` or keep the symbol rule and accept the hazards the audit lists.
* **G+C stays high either way** (two thirds of a uniform 6-letter variable region is G or C
  chemically, 73% with `GCG` clamps). Neither rule targets composition; in focused design
  `target_gc` and `target_mod_frac` do (see below).
* **Repair always costs some 7-mer coverage**, under either rule: each substitution overwrites up
  to seven 7-mers that the cycle had placed there. This is reported as `k7_valid_uncovered_nonpal`
  and `k7_chem_valid_uncovered_nonpal`.

Focused 5mC design (10,000 probes, 25 bp, `GCG` clamps, `max_homopolymer=3`, 4 nats, `l=8, k=5`
pilot model): under the symbol rule 22.6% of probes have a chemical run of four or more (13.8% a
G-run); under the chemical rule 0.0%. The information target was reached in both cases (4.00 nats)
and the share of probes carrying the pilot's strong methylated site was the same (16.4% and 16.3%).
Chemical-level stems stayed at 8.9% in both, because focused design does not constrain stems
unless `stem_len` is passed.

Composition in focused 5mC design (10,000 probes, 25 bp, `GCG` clamps, `max_homopolymer=3`,
chemical rule, 4 nats, a random `6^8` table; version 0.3.0): without composition targets the
variable region is 64.7% G+C chemically and 32.5% modified bases (`M` or `W`); with
`target_gc=0.50, target_mod_frac=0.15` it is 50.0% and 15.1%, and with `target_gc=0.45,
target_mod_frac=0.10` 45.0% and 9.95%. The chemical run rule held at 0.0% and the information
target was reached (4.00 nats) in every case. The targets describe the variable region: with the
`GCG` clamps the full probe at a 50% variable region is about 60% G+C.

DNA focused design (200,000 probes, `max_homopolymer=4`, primer `GTCTTGAT...`): runs of five formed
across the variable-region/primer junction in 642 probes before junctions were handled and in 0
after; the forbidden pattern `AAGTC` appeared across the junction in 12,321 probes before and 0
after.

These numbers were produced with the package's own generators on an NVIDIA A40 node and a CPU node
(identical results on both). Reproduce them with `examples/03_design_custom_pbm_arrays.py` or the
snippet in section 4.

## 8. What is not covered

* **G-quadruplex motifs** as such (several short G-runs separated by loops). Only single runs are
  checked.
* **Imperfect stems** (mismatches, bulges, G·T wobble) and folding energies. A stem is an exact
  reverse-complement match of `stem_len` bases.
* **Hybridisation between different probes.**
* **Composition outside focused design.** `design_focused_pbm_probes` can target chemical G+C and
  the share of modified symbols on any alphabet (`target_gc`, `target_mod_frac`); the universal and
  constrained designers do not target composition, and their G+C is whatever the alphabet gives.
* **Stems in focused design by construction.** Runs and forbidden patterns are excluded exactly;
  stems are only filtered by rejection when `stem_len` is passed.
* **Hazards inside fixed sequence.** A run inside a clamp or primer cannot be designed away;
  `design_focused_pbm_probes` reports it as `full_probe_run_violation_rate` and warns.
* **One threshold per call.** You cannot ask for symbol runs ≤ 3 and chemical runs ≤ 5 in one
  design. Design with the chemical rule at 5 and audit, or the reverse.
* **Feasibility is checked, not guaranteed.** If repair cannot clear a probe within
  `max_repair_iters`, the probe is kept and a warning says how many remain. Raise the limit, or
  relax the thresholds.
