"""Example 2: Fit OccupancyGkmModel on 6-letter 5mC Mod-uPBM data (plus custom alphabet template).

Usage:
    # Self-contained synthetic demo:
    python examples/02_fit_mod_upbm_5mc.py --demo

    # Real GEO Mod-uPBM CSV (e.g., GSM9039575 ETS1 with 3-bp 5'/3' GCG clamps around 25-bp var region):
    python examples/02_fit_mod_upbm_5mc.py \\
        --csv path/to/GSM9039575_to_DNADataset_ETS1.csv.gz \\
        --trim-5p 3 --trim-3p 3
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
    QaryPrimalGkmModel,
    compute_ds_kmer_medians,
    reverse_complement_qary_str,
)

# Template for defining ANY custom modified-base or mismatch alphabet:
#   - 6mA double-stranded (Y = 6mA, Z = T opposite 6mA):
#       ALPHABET_6MA = "ACGTYZ"
#       COMP_6MA     = (3, 2, 1, 0, 5, 4)   # A<->T, C<->G, Y<->Z
#   - 5mC + 5hmC (8-letter: M/W for 5mC, H/J for 5hmC):
#       ALPHABET_8   = "ACMHJWGT"
#       COMP_8       = (7, 6, 5, 4, 3, 2, 1, 0)  # A<->T, C<->G, M<->W, H<->J
# Always verify comp[comp[i]] == i for every symbol index i!


def _generate_synthetic_mod_upbm(
    n_probes: int = 3000,
    var_len: int = 25,
    seed: int = 7,
) -> tuple[list[str], np.ndarray]:
    """Synthetic ETS1-like TF sensitive to hemi-methylated 5mC strand asymmetry."""
    rng = np.random.default_rng(seed)
    chars = np.array(list(MOD_5MC_ALPHABET))
    motif_effects = [
        ("MTTCMG", 3.2),  # enhanced
        ("CTTCMG", 2.4),  # tolerated/enhanced top strand
        ("CTTCCG", 1.8),  # unmethylated canonical
        ("CTTCCW", 0.1),  # abolished by bottom-strand 5mC
        ("CTTCMW", 0.0),  # abolished by symmetric CpG 5mC
    ]
    seqs: list[str] = []
    y = np.zeros(n_probes, dtype=np.float32)

    for i in range(n_probes):
        s = list(rng.choice(chars, size=var_len))
        eff = 0.0
        if i % 4 != 0:
            mot, eff = motif_effects[i % len(motif_effects)]
            if rng.random() < 0.5:
                mot = reverse_complement_qary_str(mot, MOD_5MC_ALPHABET, MOD_5MC_COMP)
            pos = int(rng.integers(0, var_len - len(mot) + 1))
            s[pos : pos + len(mot)] = list(mot)
        seqs.append("".join(s))
        y[i] = float(eff + rng.normal(0.0, 0.18))
    return seqs, y


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit base-6 5mC Mod-uPBM OccupancyGkmModel.")
    ap.add_argument("--demo", action="store_true", help="Run on synthetic 5mC Mod-uPBM probes.")
    ap.add_argument("--csv", default=None, help="Path to CSV/CSV.GZ with seq and y columns.")
    ap.add_argument("--seq-col", default="seq")
    ap.add_argument("--y-col", default="y")
    ap.add_argument("--trim-5p", type=int, default=0)
    ap.add_argument("--trim-3p", type=int, default=0)
    ap.add_argument("--l", type=int, default=8)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--lam", type=float, default=150.0)
    ap.add_argument("--steps", type=int, default=260)
    ap.add_argument("--save-model", default=None)
    args = ap.parse_args()

    if args.csv:
        df = pd.read_csv(args.csv)
        seqs = df[args.seq_col].astype(str).tolist()
        if args.trim_5p > 0 or args.trim_3p > 0:
            end_trim = -args.trim_3p if args.trim_3p > 0 else None
            seqs = [s[args.trim_5p : end_trim] for s in seqs]
        y = df[args.y_col].to_numpy(dtype=np.float32)
        l_use, k_use = args.l, args.k
        print(f"Loaded {len(seqs):,} 5mC Mod-uPBM probes (len={len(seqs[0])}) from {args.csv}")
    else:
        seqs, y = _generate_synthetic_mod_upbm()
        l_use, k_use = (args.l, args.k) if args.l != 8 else (7, 5)
        print(f"[DEMO] Generated {len(seqs):,} synthetic 5mC Mod-uPBM probes (len={len(seqs[0])})")

    # Random 80/20 split: real array files are often sorted (by intensity, by probe id, ...), so
    # "first 80% / last 20%" would train and test on different kinds of probes.
    order = np.random.default_rng(0).permutation(len(seqs))
    split = int(0.8 * len(seqs))
    tr_s, te_s = [seqs[i] for i in order[:split]], [seqs[i] for i in order[split:]]
    tr_y, te_y = y[order[:split]], y[order[split:]]

    # Fast linear baseline (seconds on CPU, <0.03s on GPU)
    m_lin = QaryPrimalGkmModel(
        q=6, l=l_use, k=k_use, alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP
    )
    info_lin = m_lin.fit_ridge(tr_s, tr_y, lam=300.0)
    r_lin = float(np.corrcoef(m_lin.predict(te_s).cpu().numpy(), te_y)[0, 1])

    # Thermodynamic Langmuir + steric OccupancyGkmModel
    m_occ = OccupancyGkmModel(
        q=6, l=l_use, k=k_use, alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP
    )
    info_occ = m_occ.fit(tr_s, tr_y, lam=args.lam, n_steps=args.steps)
    r_occ = float(np.corrcoef(m_occ.predict(te_s).cpu().numpy(), te_y)[0, 1])

    print(f"Linear QaryPrimalGkm(q=6,l={l_use},k={k_use}): {info_lin['fit_sec']:.2f}s | held-out r = {r_lin:.4f}")
    print(f"Thermo OccupancyGkm(q=6,l={l_use},k={k_use}): {info_occ['fit_sec']:.2f}s | held-out r = {r_occ:.4f}")

    # Strand-specific 5mC CpG profile
    core_6mers = ["MTTCMG", "CTTCMG", "CTTCCG", "CTTCCW", "CTTCMW"]
    pred_6 = m_occ.score_short_motifs(core_6mers)
    _, emp_med, emp_cnt = compute_ds_kmer_medians(
        seqs, y, k=6, alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, target_kmers=core_6mers
    )
    print("\n5mC CpG strand-asymmetry profile (M=5mC, W=G opposite 5mC):")
    for mot, pr, em, cnt in zip(core_6mers, pred_6, emp_med, emp_cnt):
        em_txt = f"{em:+.2f} (n={int(cnt)})" if np.isfinite(em) else "n/a"
        print(f"  {mot}  occ_pred={pr:+.3f}  emp_median={em_txt}")

    print("\nTop 8 canonical methylated l-mers (energy_v, site occupancy, single-site prediction):")
    print(m_occ.top_lmers(8).to_string(index=False))

    if args.save_model:
        out_p = Path(args.save_model)
        m_occ.save(out_p)
        print(f"\nSaved checkpoint to {out_p}")


if __name__ == "__main__":
    main()
