"""Example 4: the last mile around a PBM experiment.

  A. Fit a 5mC pilot with held-out validation and a penalty chosen on held-out probes; save a
     diagnostics figure.
  B. Interpret it: energy logo, in-silico mutagenesis, strand-specific CpG methylation scan.
  C. Design a focused 5mC library at 50% chemical G+C and 15% modified bases.
  D. Assemble an order-ready Agilent 8x15K array (replicates, controls, exact feature count) and
     write the upload file; write an IDT sheet of methylated hairpins.
  E. Read a GenePix .gpr scan of that array, normalise it and fit a model from it.

Usage:
    python examples/04_wetlab_last_mile.py --demo --out-dir last_mile_demo

Everything runs on simulated data, including the scan in step E (a real run starts from your own
.gpr or Agilent Feature Extraction file: ``read_scan("slide.gpr")``). Figures need matplotlib
(``pip install "gkmpbm[plot]"``); without it the figure steps are skipped.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from gkmpbm import (
    MOD_5MC_ALPHABET,
    MOD_5MC_COMP,
    OccupancyGkmModel,
    assemble_chip,
    audit_pbm_probes,
    design_focused_pbm_probes,
    encode_qary_seqs,
    energy_matrix,
    export_order,
    fit_cv,
    generate_qary_eulerian_debruijn,
    ism,
    modification_scan,
    normalize_pbm_slide,
    read_gpr,
    reverse_complement_qary_str,
    slice_debruijn_to_probes,
)

PRIMER_3P = "GTCTGTGTTCCGTTGTCCGTGCTG"   # constant 3' primer of the DNA array (probes are 3 + 33 + 24 = 60 nt)


def _affinity(seqs: list[str], alphabet: str, comp: tuple[int, ...], consensus: str, mismatch_cost: float,
              special: dict[tuple[int, str], float] | None = None) -> np.ndarray:
    """Simulated affinity K(s) = sum over sites on both strands of exp(-energy), where a site's
    energy is ``mismatch_cost`` kT per mismatch to ``consensus`` (or ``special[(position, symbol)]``)."""
    cost = np.full((len(consensus), len(alphabet)), float(mismatch_cost))
    for j, sym in enumerate(consensus):
        cost[j, alphabet.index(sym)] = 0.0
    for (j, sym), val in (special or {}).items():
        cost[j, alphabet.index(sym)] = val
    top = encode_qary_seqs(seqs, alphabet=alphabet).astype(np.int64)
    bottom = np.asarray(comp)[top[:, ::-1]]
    pos = np.arange(len(consensus))
    k = np.zeros(len(seqs))
    for strand in (top, bottom):
        windows = np.lib.stride_tricks.sliding_window_view(strand, len(consensus), axis=1)
        k += np.exp(-cost[pos, windows].sum(axis=2)).sum(axis=1)
    return k


def _synthetic_mod_pilot(n_probes: int = 4000, var_len: int = 25, seed: int = 7) -> tuple[list[str], np.ndarray]:
    """A factor that reads top-strand CpG methylation: CTTCMG binds best, the unmethylated CTTCCG
    2.2-fold weaker (0.8 kT), and a methyl group on the other strand (CTTC[C/M]W) abolishes binding."""
    rng = np.random.default_rng(seed)
    chars = np.array(list(MOD_5MC_ALPHABET))
    variants = ["CTTCMG", "CTTCMG", "CTTCCG", "CTTCCW", "CTTCMW"]
    seqs = []
    for _ in range(n_probes):
        s = list(rng.choice(chars, size=var_len))
        for _ in range(int(rng.choice([0, 1, 2], p=[0.35, 0.5, 0.15]))):
            mot = variants[int(rng.integers(len(variants)))]
            if rng.random() < 0.5:
                mot = reverse_complement_qary_str(mot, MOD_5MC_ALPHABET, MOD_5MC_COMP)
            pos = int(rng.integers(0, var_len - len(mot) + 1))
            s[pos : pos + len(mot)] = list(mot)
        seqs.append("".join(s))
    k = _affinity(seqs, MOD_5MC_ALPHABET, MOD_5MC_COMP, "CTTCMG", 2.0, special={(4, "C"): 0.8, (5, "W"): 3.0})
    y = 4.0 * k / (1.0 + k) + rng.normal(0.0, 0.12, size=n_probes)
    return seqs, y.astype(np.float32)


def _simulate_gpr(chip: pd.DataFrame, path: Path, n_cols: int = 164, seed: int = 3) -> None:
    """Write a two-colour GenePix file for ``chip``: Alexa647 protein signal (635 nm) and Cy3 DNA
    stain (532 nm), with uneven DNA per spot, a gradient across the slide and a few flagged spots."""
    rng = np.random.default_rng(seed)
    n = len(chip)
    seqs = chip["seq"].tolist()
    k = _affinity([s[3:36] for s in seqs], "ACGT", (3, 2, 1, 0), "TGACTCA", 1.6)   # an AP-1-like factor
    binding = 250.0 + 6000.0 * k / (0.6 + k)
    n_a = np.array([s.count("A") for s in seqs])                 # Cy3-dUTP goes in opposite every template A
    row, col = np.arange(n) // n_cols + 1, np.arange(n) % n_cols + 1
    dna_amount = np.exp(rng.normal(0.0, 0.25, size=n))
    gradient = 1.0 + 1.2 * row / row.max()
    protein = 120.0 + binding * dna_amount * gradient * np.exp(rng.normal(0.0, 0.08, size=n))
    cy3 = 90.0 + (200.0 + 150.0 * n_a) * dna_amount * np.exp(rng.normal(0.0, 0.03, size=n))
    flags = np.zeros(n, dtype=int)
    flags[rng.choice(n, size=n // 200, replace=False)] = -100   # spots the operator marked bad
    cols = {
        "Block": 1, "Column": col, "Row": row, "Name": chip["probe_id"], "ID": chip["probe_id"],
        "F635 Median": np.round(protein, 1), "B635 Median": 120.0, "F635 % Sat.": 0,
        "F532 Median": np.round(cy3, 1), "B532 Median": 90.0, "F532 % Sat.": 0, "Flags": flags,
    }
    table = pd.DataFrame(cols)
    header = ['"Type=GenePix Results 3"', '"Wavelengths=635\t532"', '"Scanner=simulated"']
    with open(path, "w", encoding="latin-1") as fh:
        fh.write(f"ATF\t1.0\n{len(header)}\t{table.shape[1]}\n" + "\n".join(header) + "\n")
        fh.write("\t".join(f'"{c}"' for c in table.columns) + "\n")
        table.to_csv(fh, sep="\t", header=False, index=False, quoting=2)   # quote the text columns


def main() -> None:
    ap = argparse.ArgumentParser(description="Validation, interpretation, composition control, chip export, scan import.")
    ap.add_argument("--demo", action="store_true", help="Run on simulated data (the only mode of this example).")
    ap.add_argument("--out-dir", default="last_mile_demo")
    ap.add_argument("--steps", type=int, default=220)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from gkmpbm import plot_energy_logo, plot_fit_diagnostics, plot_ism_heatmap, plot_modification_scan

        have_mpl = True
    except ImportError:
        have_mpl = False
        print("matplotlib is not installed: skipping the figures.")

    # ------------------------------------------------------------------ A. validated pilot fit
    seqs, y = _synthetic_mod_pilot()
    pilot = OccupancyGkmModel(q=6, l=7, k=5, alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP)
    cv = fit_cv(pilot, seqs, y, lam=[100.0, 200.0, 400.0], val_frac=0.2, n_steps=args.steps, return_predictions=True)
    print(f"[A] penalty chosen on held-out probes: lam = {cv['best_lam']:g}")
    print(f"    held-out r = {cv['val_r']:.3f}, rho = {cv['val_rho']:.3f}, top-1% precision = {cv['val_top_precision']:.2f}, "
          f"{cv['kmer_k']}-mer median r = {cv['val_kmer_median_r']:.3f}; train r = {cv['train_r']:.3f}")
    if have_mpl:
        held = [seqs[int(i)] for i in cv["val_index"]]
        fig_d, _ = plot_fit_diagnostics(pilot, held, cv["val_y"], pred=cv["val_pred"], title="Held-out probes of the pilot",
                                        path=out / "fit_diagnostics.png")
        plt.close(fig_d)

    # ------------------------------------------------------------------ B. interpretation
    probe = "ATGACTTCCGATGACATGATAGTCA"
    scan = modification_scan(pilot, probe)           # CG -> MG / CW / MW at every CpG, in kT
    print("[B] CpG methylation scan of a probe (ddG in kT, negative = binds better):")
    print(scan.to_string(index=False, float_format=lambda v: f"{v:+.2f}"))
    site = modification_scan(pilot, "CTTCCG").iloc[0]   # the site alone, averaged over all flanks
    print(f"    the site alone: MG {site['MG']:+.2f}, CW {site['CW']:+.2f}, MW {site['MW']:+.2f} kT "
          "(simulated: -0.8, +2.2, +2.2)")
    if have_mpl:
        for fig_ax, fname in (
            (plot_energy_logo(energy_matrix(pilot), title="Energy logo of the top site"), "energy_logo.png"),
            (plot_ism_heatmap(ism(pilot, probe), title="In-silico mutagenesis"), "ism_heatmap.png"),
            (plot_modification_scan(scan, title="CpG methylation scan"), "modification_scan.png"),
        ):
            fig_ax.figure.savefig(out / fname, dpi=200, facecolor="#ffffff")
            plt.close(fig_ax.figure)

    # ------------------------------------------------------------------ C. composition-controlled focused design
    common = dict(n_probes=5000, var_len=25, target_excess_kl_nats=3.0, max_homopolymer=3, hazard_identity="chemical",
                  clamp_5p="GCG", clamp_3p="GCG", seed=42)
    plain, _ = design_focused_pbm_probes(pilot, **common)
    tuned, cal = design_focused_pbm_probes(pilot, target_gc=0.50, target_mod_frac=0.15, **common)
    for name, probes in (("no composition target", plain), ("target_gc=0.50, target_mod_frac=0.15", tuned)):
        aud = audit_pbm_probes(probes, alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, var_start=3, var_end=28, kmer_sizes=(6,))
        print(f"[C] {name}: chemical G+C {aud['chem_gc_frac_var']:.1%}, modified bases {aud['mod_frac_var']:.1%} "
              "(variable region)")
    print(f"    information target reached: {cal['reached_target']} ({cal['excess_kl_nats']:.2f} nats); "
          f"composition cost {cal['composition_kl_nats']:.2f} nats")

    # ------------------------------------------------------------------ D. order-ready outputs
    # A 4-letter universal library for an Agilent array (in-situ synthesis is A/C/G/T only) ...
    cycle = generate_qary_eulerian_debruijn(q=4, order=8, seed=1)
    library = slice_debruijn_to_probes(cycle, order=8, var_len=33, alphabet="ACGT", clamp_5p="GCG", clamp_3p=PRIMER_3P)
    chip, chip_info = assemble_chip(library, chip_format="8x15K", n_replicates=4, positive_sites=["TGACTCA"], seed=1)
    chip.to_csv(out / "chip_layout.csv", index=False)          # keep this: it maps the scan back to sequences
    order = export_order(chip, out / "agilent_upload.txt", vendor="agilent")
    print(f"[D] 8x15K array: {chip_info['n_features']:,} features = {chip_info['n_library']:,} probes x "
          f"{chip_info['library_copies_min']}-{chip_info['library_copies_max']} copies + {chip_info['n_negative']} negative and "
          f"{chip_info['n_positive']} positive controls x {chip_info['control_replicates']}; wrote {Path(order['files'][0]).name}")
    # ... and chemically synthesised methylated hairpins for a low-throughput follow-up
    idt = export_order(tuned[:24], out / "idt_hairpins.tsv", vendor="idt", alphabet=MOD_5MC_ALPHABET, strands="hairpin")
    print(f"    IDT sheet: {idt['n_rows']} hairpins, {idt['min_len']}-{idt['max_len']} nt, "
          f"up to {idt['max_modified_per_oligo']} 5-methyl-dC each")

    # ------------------------------------------------------------------ E. from the scanner to a model
    _simulate_gpr(chip, out / "slide.gpr")
    table, norm = normalize_pbm_slide(read_gpr(out / "slide.gpr"), probe_map=chip)
    table.to_csv(out / "pbm_table.csv", index=False)
    print(f"[E] {norm['n_features']:,} spots -> {norm['n_sequences']:,} sequences (flagged {norm['n_flagged']}, "
          f"DNA-poor or DNA-rich {norm['n_dna_outliers']}); DNA normalisation: {norm['dna_method']}, detrending: {norm['detrend']}")
    var = [s[3:36] for s in table["seq"]]                      # fit on the variable region only
    model = OccupancyGkmModel(l=7, k=5)
    fit = model.fit(var, table["y"].to_numpy(), y_transform="shifted_log", n_steps=args.steps, val_frac=0.2)
    print(f"    fit from the scan: held-out r = {fit['val_r']:.3f}, rho = {fit['val_rho']:.3f}; "
          f"top 7-mer {model.top_lmers(1)['lmer'].iloc[0]} (simulated site: TGACTCA, which reads TGAGTCA on the other strand)")
    print(f"Outputs are in {out.resolve()}")


if __name__ == "__main__":
    main()
