"""Example 1: Fit OccupancyGkmModel on 4-letter Ex-uPBM data & score distal flanks / mutants.

Usage:
    # Self-contained synthetic demo (no external files needed):
    python examples/01_fit_ex_upbm_and_flanks.py --demo

    # Real GEO / lab CSV (e.g., GSM9039581 ETS1 with 42-bp variable + 18-bp 3' primer):
    python examples/01_fit_ex_upbm_and_flanks.py \\
        --csv path/to/GSM9039581_to_DNADataset_ETS1.csv.gz \\
        --trim-3p 18 \\
        --save-model ets1_ex_upbm.pt
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from gkmpbm import (
    DNA4_ALPHABET,
    DNA4_COMP,
    OccupancyGkmModel,
    compute_ds_kmer_medians,
    reverse_complement_qary_str,
)


def _generate_synthetic_ex_upbm(
    n_probes: int = 4000,
    var_len: int = 36,
    seed: int = 42,
) -> tuple[list[str], np.ndarray]:
    """Synthetic ETS1-like TF with distal 3' flanking preference (TTCCGGAA > TTCCGGCC)."""
    rng = np.random.default_rng(seed)
    bases = np.array(list(DNA4_ALPHABET))
    flank_bonus = {"AA": 3.5, "TC": 3.2, "AG": 2.4, "AC": 2.1, "GC": 1.2, "CC": 0.4, "GG": 0.5}
    seqs: list[str] = []
    y = np.zeros(n_probes, dtype=np.float32)

    for i in range(n_probes):
        s = list(rng.choice(bases, size=var_len))
        signal = 0.0
        if i % 3 != 0:
            fl2 = "".join(rng.choice(bases, size=2))
            motif = "ACTTCCGG" + fl2
            pos = int(rng.integers(0, var_len - len(motif) + 1))
            # Mild 5'->3' steric attenuation mimicking glass-slide accessibility
            steric = 1.4 - 0.65 * (pos / max(var_len - len(motif), 1))
            if rng.random() < 0.5:
                motif = reverse_complement_qary_str(motif, DNA4_ALPHABET, DNA4_COMP)
            s[pos : pos + len(motif)] = list(motif)
            signal = steric * flank_bonus.get(fl2, 1.5)
        seqs.append("".join(s))
        y[i] = float(signal + rng.normal(0.0, 0.20))
    return seqs, y


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit Ex-uPBM OccupancyGkmModel and score flanks.")
    ap.add_argument("--demo", action="store_true", help="Run on synthetic ETS1-like PBM probes.")
    ap.add_argument("--csv", default=None, help="Path to CSV/CSV.GZ with seq and y columns.")
    ap.add_argument("--seq-col", default="seq")
    ap.add_argument("--y-col", default="y")
    ap.add_argument("--trim-5p", type=int, default=0)
    ap.add_argument("--trim-3p", type=int, default=18, help="Constant 3' primer length to trim.")
    ap.add_argument("--l", type=int, default=11)
    ap.add_argument("--k", type=int, default=7)
    ap.add_argument("--lam", type=float, default=200.0)
    ap.add_argument("--steps", type=int, default=320)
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
        print(f"Loaded {len(seqs):,} probes (len={len(seqs[0])}) from {args.csv}")
    else:
        seqs, y = _generate_synthetic_ex_upbm()
        l_use, k_use = (args.l, args.k) if args.l != 11 else (9, 6)
        print(f"[DEMO] Generated {len(seqs):,} synthetic Ex-uPBM probes (len={len(seqs[0])})")

    # Random 80/20 split: real array files are often sorted (by intensity, by probe id, ...), so
    # "first 80% / last 20%" would train and test on different kinds of probes.
    order = np.random.default_rng(0).permutation(len(seqs))
    split = int(0.8 * len(seqs))
    tr_s, te_s = [seqs[i] for i in order[:split]], [seqs[i] for i in order[split:]]
    tr_y, te_y = y[order[:split]], y[order[split:]]

    model = OccupancyGkmModel(q=4, l=l_use, k=k_use)
    info = model.fit(tr_s, tr_y, lam=args.lam, n_steps=args.steps)
    preds = model.predict(te_s).detach().cpu().numpy()
    r_val = float(np.corrcoef(preds, te_y)[0, 1])
    print(f"Fitted OccupancyGkmModel(q=4, l={l_use}, k={k_use}) in {info['fit_sec']:.2f}s | held-out r = {r_val:.4f}")

    assert model.alpha_pos is not None
    steric = model.alpha_pos.detach().cpu().numpy()
    print(
        f"Learned steric profile alpha_pos: 5'={steric[0]:.2f} -> mid={steric[len(steric)//2]:.2f} -> 3'={steric[-1]:.2f}"
    )

    flank_8mers = ["TTCCGG" + b1 + b2 for b1, b2 in itertools.product(DNA4_ALPHABET, repeat=2)]
    fl_scores = model.score_short_motifs(flank_8mers)
    _, fl_meds, fl_cnts = compute_ds_kmer_medians(
        te_s, te_y, k=8, alphabet=DNA4_ALPHABET, comp=DNA4_COMP, target_kmers=flank_8mers
    )
    print("\nTop 6 predicted distal flanks (TTCCGGXX):")
    for idx in np.argsort(-fl_scores)[:6]:
        emp_txt = f"{fl_meds[idx]:+.2f} (n={int(fl_cnts[idx])})" if np.isfinite(fl_meds[idx]) else "n/a"
        print(f"  {flank_8mers[idx]}  pred={fl_scores[idx]:+.3f}  emp_median={emp_txt}")

    if args.save_model:
        out_p = Path(args.save_model)
        model.save(out_p)
        reloaded = OccupancyGkmModel.load(out_p, device=model.device)
        diff = float(np.max(np.abs(reloaded.predict(te_s[:64]).cpu().numpy() - preds[:64])))
        print(f"\nSaved & verified reload from {out_p} (max |diff| = {diff:.2e})")


if __name__ == "__main__":
    main()
