"""Example 3: Design compact base-6 Eulerian, hairpin-safe Mod-uPBM, and focused 10K DNA PBM arrays.

Usage:
    python examples/03_design_custom_pbm_arrays.py --demo
    python examples/03_design_custom_pbm_arrays.py --out-dir my_arrays/ --n-safe 47061 --n-focused 10000
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from gkmpbm import (
    DNA4_ALPHABET,
    DNA4_COMP,
    MOD_5MC_ALPHABET,
    MOD_5MC_COMP,
    OccupancyGkmModel,
    audit_pbm_probes,
    design_constrained_mod_upbm_probes,
    design_focused_pbm_probes,
    generate_qary_eulerian_debruijn,
    reverse_complement_qary_str,
    slice_debruijn_to_probes,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Design universal, constrained, and focused PBM arrays.")
    ap.add_argument("--demo", action="store_true", help="Run fast demo sizes (still covers 100% of 6^7).")
    ap.add_argument("--n-safe", type=int, default=47061)
    ap.add_argument("--n-focused", type=int, default=10000)
    ap.add_argument("--kl-nats", type=float, default=5.0)
    ap.add_argument("--out-dir", default=None, help="Optional directory to write probe CSVs.")
    args = ap.parse_args()

    n_safe = 2000 if (args.demo and args.n_safe == 47061) else args.n_safe
    n_focus = 1000 if (args.demo and args.n_focused == 10000) else args.n_focused

    # 1. Native base-6 Eulerian 1x array (covers 100% of all 6^7 = 279,936 7-mers in 14,734 probes!)
    t0 = time.perf_counter()
    cyc = generate_qary_eulerian_debruijn(q=6, order=7, seed=42)
    probes_1x = slice_debruijn_to_probes(cyc, order=7, var_len=25, alphabet=MOD_5MC_ALPHABET)
    aud_1x = audit_pbm_probes(probes_1x, alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, var_start=3, var_end=28)
    print(
        f"[1] Native base-6 Eulerian 1x ({time.perf_counter() - t0:.2f}s): n={len(probes_1x):,} probes | "
        f"7-mer cov={100*aud_1x['k7_coverage_frac']:.2f}% (min={aud_1x['k7_nonpal_min']}) | "
        f"6-mer cov={100*aud_1x['k6_coverage_frac']:.2f}% (min={aud_1x['k6_nonpal_min']}) | "
        f"any_viol={100*aud_1x['any_violation_rate']:.2f}%"
    )

    # 2. Hazard-repaired Mod-uPBM array. Hazards (runs >= 4, stems >= 6 bp) can be judged two ways:
    #    on the alphabet symbols (default: GWGW is not a run), or on the chemical bases of the
    #    synthesised strand (M is a cytosine, W is a guanine: GWGW is four guanines).
    #    The audit always reports both, so you can see what each choice leaves behind.
    safe_by_identity: dict[str, list[str]] = {}
    for identity, iters in (("symbol", 12), ("chemical", 60)):
        t0 = time.perf_counter()
        safe_by_identity[identity], rep = design_constrained_mod_upbm_probes(
            n_probes=n_safe, var_len=25, order=7, max_homopolymer=3, stem_len=6, seed=42,
            hazard_identity=identity, max_repair_iters=iters, return_report=True,
        )
        vtag = "chem_valid" if identity == "chemical" else "valid"
        vlabel = "chem-valid" if identity == "chemical" else "valid"
        print(
            f"[2] Repaired base-6, hazard_identity={identity!r} ({time.perf_counter() - t0:.2f}s): n={len(safe_by_identity[identity]):,} | "
            f"symbol level: run>=4 {100*rep['symbol_homopolymer_violation_rate']:.2f}%, stem>=6bp {100*rep['symbol_internal_stem_violation_rate']:.2f}% | "
            f"chemical level: run>=4 {100*rep['chem_homopolymer_violation_rate']:.2f}% (G-run {100*rep['chem_G_run_ge4_rate']:.2f}%), "
            f"stem>=6bp {100*rep['chem_internal_stem_violation_rate']:.2f}%, GC {100*rep['chem_gc_frac']:.1f}% | "
            f"{vlabel} 6-mer cov={100*rep[f'k6_{vtag}_coverage_frac']:.2f}% (min={rep[f'k6_{vtag}_nonpal_min']}), "
            f"{vlabel} 7-mers on no probe: {rep[f'k7_{vtag}_uncovered_nonpal']:,} of {rep[f'k7_{vtag}_total_nonpal']:,}"
        )

    # 3. Pilot-to-Focused 4-letter DNA PBM library via flat KL-Boltzmann DP
    rng = np.random.default_rng(123)
    bases = np.array(list(DNA4_ALPHABET))
    pilot_seqs, pilot_y = [], np.zeros(1200, dtype=np.float32)
    for i in range(1200):
        s = list(rng.choice(bases, size=36))
        if i % 3 == 0:
            mot = "TTCCGGT" if rng.random() < 0.5 else reverse_complement_qary_str("TTCCGGT", DNA4_ALPHABET, DNA4_COMP)
            pos = int(rng.integers(2, 27))
            s[pos : pos + len(mot)] = list(mot)
            pilot_y[i] = 3.0 + float(rng.normal(0.0, 0.2))
        else:
            pilot_y[i] = float(rng.normal(0.0, 0.2))
        pilot_seqs.append("".join(s))

    l_pilot, k_pilot = (7, 5) if args.demo else (11, 7)
    pilot = OccupancyGkmModel(q=4, l=l_pilot, k=k_pilot)
    pilot.fit(pilot_seqs, pilot_y, lam=100.0, n_steps=160)

    focused_probes, cal = design_focused_pbm_probes(
        pilot,
        n_probes=n_focus,
        var_len=36,
        target_excess_kl_nats=args.kl_nats,
        target_gc=0.50,
        max_homopolymer=4,
        primer_3p="GTCTTGATTCGCTTGACGCTGCTG",
        seed=42,
    )
    hit_rate = float(np.mean([("TTCCGGT" in p[:36] or "ACCGGAA" in p[:36]) for p in focused_probes]))
    print(
        f"[3] Focused KL-Boltzmann DNA PBM (l={l_pilot}): n={len(focused_probes):,} probes (len={len(focused_probes[0])}) | "
        f"excess_KL={cal['excess_kl_nats']:.2f} nats, GC={cal['expected_gc']:.3f} | "
        f"TTCCGGT motif fraction={100*hit_rate:.1f}%"
    )

    # 4. Pilot-to-Focused 6-letter 5mC Mod-uPBM library via native base-6 KL-Boltzmann DP
    chars6 = np.array(list(MOD_5MC_ALPHABET))
    mod_seqs, mod_y = [], np.zeros(1200, dtype=np.float32)
    for i in range(1200):
        s = list(rng.choice(chars6, size=25))
        if i % 3 == 0:
            mot = "CTTCMG" if rng.random() < 0.5 else reverse_complement_qary_str("CTTCMG", MOD_5MC_ALPHABET, MOD_5MC_COMP)
            pos = int(rng.integers(1, 18))
            s[pos : pos + len(mot)] = list(mot)
            mod_y[i] = 3.2 + float(rng.normal(0.0, 0.2))
        else:
            mod_y[i] = float(rng.normal(0.0, 0.2))
        mod_seqs.append("".join(s))

    l_mod, k_mod = (6, 4) if args.demo else (8, 5)
    mod_pilot = OccupancyGkmModel(q=6, l=l_mod, k=k_mod, alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP)
    mod_pilot.fit(mod_seqs, mod_y, lam=80.0, n_steps=160)

    focused_mod_probes, cal_mod = design_focused_pbm_probes(
        mod_pilot,
        n_probes=n_focus,
        var_len=25,
        target_excess_kl_nats=3.5,
        max_homopolymer=3,
        clamp_5p="GCG",
        clamp_3p="GCG",
        seed=42,
    )
    aud_fmod = audit_pbm_probes(
        focused_mod_probes, alphabet=MOD_5MC_ALPHABET, comp=MOD_5MC_COMP, var_start=3, var_end=28, max_homopolymer=3
    )
    mod_hit_rate = float(np.mean([("CTTCMG" in p[3:28] or "CWGAAG" in p[3:28]) for p in focused_mod_probes]))
    print(
        f"[4] Focused KL-Boltzmann 5mC Mod-uPBM (q=6, l={l_mod}): n={len(focused_mod_probes):,} probes "
        f"(len={len(focused_mod_probes[0])}) | excess_KL={cal_mod['excess_kl_nats']:.2f} nats | "
        f"homo>=4={100*aud_fmod['homopolymer_violation_rate']:.2f}% (chemical level: {100*aud_fmod['chem_homopolymer_violation_rate']:.2f}%; "
        f"pass hazard_identity='chemical' to forbid those too) | "
        f"CTTCMG/CWGAAG motif fraction={100*mod_hit_rate:.1f}%"
    )

    if args.out_dir:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for fname, plist in [
            ("mod_upbm_eulerian_1x.csv", probes_1x),
            ("mod_upbm_safe.csv", safe_by_identity["symbol"]),
            ("mod_upbm_safe_chemical.csv", safe_by_identity["chemical"]),
            ("focused_dna_pbm.csv", focused_probes),
            ("focused_mod_upbm_5mc.csv", focused_mod_probes),
        ]:
            pd.DataFrame({"probe_id": [f"p_{i:06d}" for i in range(len(plist))], "seq": plist}).to_csv(
                out / fname, index=False
            )
        print(f"\nSaved probe CSVs to {out}")


if __name__ == "__main__":
    main()
