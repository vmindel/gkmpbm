"""Command-line interface for gkmpbm (universal, constrained, and focused PBM design & modeling)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import pandas as pd

from .lmer_table import BASIS_MODES, RESPONSE_TRANSFORMS, PrimalGkmModel, load_checkpoint, transform_response
from .pbm import (
    DNA4_ALPHABET,
    DNA4_COMP,
    HAZARD_IDENTITIES,
    MOD_5MC_ALPHABET,
    MOD_5MC_COMP,
    OccupancyGkmModel,
    QaryPrimalGkmModel,
    audit_pbm_probes,
    design_constrained_mod_upbm_probes,
    design_focused_pbm_probes,
    generate_qary_eulerian_debruijn,
    slice_debruijn_to_probes,
    universal_probes_per_cycle,
)


def _resolve_comp(alphabet: str, comp_arg: str | None) -> tuple[int, ...]:
    alpha_u = alphabet.upper()
    if comp_arg is not None and comp_arg.strip():
        vals = tuple(int(x.strip()) for x in comp_arg.split(","))
        if len(vals) != len(alpha_u):
            raise ValueError(f"--comp length {len(vals)} != len(alphabet) {len(alpha_u)}.")
        return vals
    if alpha_u == DNA4_ALPHABET:
        return DNA4_COMP
    if alpha_u == MOD_5MC_ALPHABET:
        return MOD_5MC_COMP
    raise ValueError(
        f"Custom alphabet {alpha_u!r} requires explicit --comp involution (comma-separated ints)."
    )


# Each model type has its own penalty scale, so --lam has no single sensible default.
_DEFAULT_LAM_OCCUPANCY = 200.0   # OccupancyGkmModel.fit: weight decay on w (y is standardised by default)
_DEFAULT_LAM_LINEAR = 1e4        # QaryPrimalGkmModel.fit_ridge: ridge penalty of the linear solve


def _load_any_model(path: str | Path, device: str | None = None):
    """Read a checkpoint once (tensors and plain values only) and build the model class it names."""
    ck = load_checkpoint(path)
    cls_name = ck.get("model_class")
    classes = {
        "OccupancyGkmModel": OccupancyGkmModel,
        "QaryPrimalGkmModel": QaryPrimalGkmModel,
        "PrimalGkmModel": PrimalGkmModel,
    }
    if cls_name not in classes:
        raise ValueError(f"Unrecognized model_class {cls_name!r} in {path}.")
    return classes[cls_name].load(ck, device=device)


def _parse_kmer_sizes(arg: str) -> tuple[int, ...]:
    return tuple(int(x) for x in arg.split(",") if x.strip())


def _parse_clip_quantiles(arg: str | None) -> tuple[float, float] | None:
    if arg is None or not str(arg).strip():
        return None
    parts = [x.strip() for x in str(arg).split(",") if x.strip()]
    if len(parts) != 2:
        raise ValueError(f"--y-clip-quantiles expects 'LO,HI' (two floats), got {arg!r}.")
    return (float(parts[0]), float(parts[1]))


def _opt_int_none(val: int | None, *, disable_zero: bool = False) -> int | None:
    if val is None:
        return None
    iv = int(val)
    if iv < 0 or (disable_zero and iv == 0):
        return None
    return iv


def _read_table(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    name = p.name.lower()
    sep = "\t" if (".tsv" in name or name.endswith(".txt")) else ","
    return pd.read_csv(p, sep=sep)


def _write_probes_csv(probes: Sequence[str], out_path: str | Path, prefix: str = "probe") -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {"probe_id": [f"{prefix}_{i:06d}" for i in range(len(probes))], "seq": list(probes)}
    )
    df.to_csv(p, index=False)


def _cmd_design_universal(args: argparse.Namespace) -> None:
    alpha = args.alphabet.upper()
    comp = _resolve_comp(alpha, args.comp)
    q = len(alpha)
    max_hp = _opt_int_none(args.max_homopolymer, disable_zero=False)
    st_len = _opt_int_none(args.stem_len, disable_zero=True)
    per_cycle = universal_probes_per_cycle(q=q, order=args.order, var_len=args.var_len)
    if args.mode == "eulerian":
        cyc = generate_qary_eulerian_debruijn(q=q, order=args.order, seed=args.seed)
        probes = slice_debruijn_to_probes(
            cyc,
            order=args.order,
            var_len=args.var_len,
            alphabet=alpha,
            clamp_5p=args.clamp_5p,
            clamp_3p=args.clamp_3p,
        )
        if args.primer_3p:
            probes = [f"{s}{args.primer_3p}" for s in probes]
    else:
        probes = design_constrained_mod_upbm_probes(
            n_probes=args.n_probes,
            var_len=args.var_len,
            order=args.order,
            alphabet=alpha,
            comp=comp,
            max_homopolymer=max_hp,
            stem_len=st_len,
            min_loop=args.min_loop,
            clamp_5p=args.clamp_5p,
            clamp_3p=args.clamp_3p,
            seed=args.seed,
            hazard_identity=args.hazard_identity,
            chem_map=args.chem_map,
            max_repair_iters=args.max_repair_iters,
            primer_3p=args.primer_3p,
            require_full_cycle=args.require_full_cycle,
        )

    _write_probes_csv(probes, args.out, prefix=f"{args.mode}_q{q}_o{args.order}")
    var_start = len(args.clamp_5p)
    var_end = var_start + args.var_len
    stats = audit_pbm_probes(
        probes,
        alphabet=alpha,
        comp=comp,
        var_start=var_start,
        var_end=var_end,
        max_homopolymer=max_hp,
        stem_len=st_len,
        min_loop=args.min_loop,
        kmer_sizes=(args.order - 1, args.order),
        chem_map=args.chem_map,
    )
    if args.mode == "constrained":
        stats["cycle_probes_1x"] = per_cycle
        stats["truncated_below_1x_cycle"] = bool(len(probes) < per_cycle)
    print(f"Wrote {len(probes):,} probes to {args.out}")
    print(json.dumps(stats, indent=2))


def _cmd_audit(args: argparse.Namespace) -> None:
    alpha = args.alphabet.upper()
    comp = _resolve_comp(alpha, args.comp)
    max_hp = _opt_int_none(args.max_homopolymer, disable_zero=False)
    st_len = _opt_int_none(args.stem_len, disable_zero=True)
    p = Path(args.input)
    if p.suffix.lower() in (".txt", ".fa", ".fasta"):
        lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith(">")]
        seqs = lines
    else:
        df = _read_table(p)
        seqs = df[args.seq_col].astype(str).tolist()
    if not seqs:
        raise ValueError(f"No sequences found in {p}.")
    var_start = int(args.var_start) if args.var_start is not None else 0
    var_end = int(args.var_end) if args.var_end is not None else len(seqs[0])
    stats = audit_pbm_probes(
        seqs,
        alphabet=alpha,
        comp=comp,
        var_start=var_start,
        var_end=var_end,
        max_homopolymer=max_hp,
        stem_len=st_len,
        min_loop=args.min_loop,
        kmer_sizes=_parse_kmer_sizes(args.kmer_sizes),
        chem_map=args.chem_map,
        forbidden_patterns=args.forbid_pattern or (),
    )
    print(json.dumps(stats, indent=2))


def _cmd_fit(args: argparse.Namespace) -> None:
    alpha = args.alphabet.upper()
    comp = _resolve_comp(alpha, args.comp)
    q = len(alpha)
    df = _read_table(args.csv)
    seqs = df[args.seq_col].astype(str).tolist()
    if args.trim_5p > 0 or args.trim_3p > 0:
        end_trim = -args.trim_3p if args.trim_3p > 0 else None
        seqs = [s[args.trim_5p : end_trim] for s in seqs]
    y = df[args.y_col].to_numpy(dtype="float32")
    clip_q = _parse_clip_quantiles(args.y_clip_quantiles)

    if args.linear:
        lam = _DEFAULT_LAM_LINEAR if args.lam is None else args.lam
        model = QaryPrimalGkmModel(
            q=q, l=args.l, k=args.k, alphabet=alpha, comp=comp, basis_mode=args.basis_mode, device=args.device
        )
        info = model.fit_ridge(
            seqs,
            y,
            lam=lam,
            y_transform=args.y_transform,
            y_clip_quantiles=clip_q,
            asinh_cofactor=args.asinh_cofactor,
        )
    else:
        lam = _DEFAULT_LAM_OCCUPANCY if args.lam is None else args.lam
        model = OccupancyGkmModel(
            q=q, l=args.l, k=args.k, alphabet=alpha, comp=comp, basis_mode=args.basis_mode, device=args.device
        )
        info = model.fit(
            seqs,
            y,
            lam=lam,
            n_steps=args.steps,
            standardize_y=not args.no_standardize_y,
            y_transform=args.y_transform,
            y_clip_quantiles=clip_q,
            asinh_cofactor=args.asinh_cofactor,
        )

    print(f"Fit complete ({model.__class__.__name__}, q={q}, l={args.l}, k={args.k}): {json.dumps(info)}")
    if args.save_model:
        model.save(args.save_model)
        print(f"Saved model checkpoint to {args.save_model}")
    if args.out_preds:
        preds = model.predict(seqs).detach().cpu().numpy()
        out_p = Path(args.out_preds)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if model.y_transform_meta is not None:
            y_tr = transform_response(y, meta=model.y_transform_meta)
            pred_raw = model.predict(seqs, inverse_transform=True).detach().cpu().numpy()
            out_df = pd.DataFrame(
                {"seq": seqs, "y": y, "y_transformed": y_tr, "pred": preds, "pred_raw": pred_raw}
            )
        else:
            out_df = pd.DataFrame({"seq": seqs, "y": y, "pred": preds})
        out_df.to_csv(out_p, index=False)
        print(f"Wrote predictions to {out_p}")
    if args.top_lmers > 0:
        print(f"\nTop {args.top_lmers} l-mers:")
        print(model.top_lmers(args.top_lmers).to_string(index=False))
    if args.score_motifs:
        motifs = [
            ln.strip()
            for ln in Path(args.score_motifs).read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith("#")
        ]
        scores = model.score_short_motifs(motifs)
        print("\nMotif scores:")
        for m, sc in zip(motifs, scores):
            print(f"  {m}\t{float(sc):+.4f}")


def _cmd_design_focused(args: argparse.Namespace) -> None:
    model = _load_any_model(args.model, device=args.device)
    model_q = 4 if isinstance(model, PrimalGkmModel) else int(model.q)
    if args.max_homopolymer is None:
        max_hp = 3 if model_q >= 6 else 4
    elif args.max_homopolymer < 0:
        max_hp = None
    else:
        max_hp = int(args.max_homopolymer)

    if args.gc is None:
        target_gc: float | str | None = "auto"   # 0.5 for ACGT DNA, no GC target otherwise
    elif args.gc < 0:
        target_gc = None
    else:
        target_gc = float(args.gc)               # an explicit value on a non-DNA alphabet is an error

    st_len = _opt_int_none(args.stem_len, disable_zero=True)
    probes, cal = design_focused_pbm_probes(
        model,
        n_probes=args.n_probes,
        var_len=args.var_len,
        target_excess_kl_nats=args.kl_nats,
        target_gc=target_gc,
        max_homopolymer=max_hp,
        forbidden_patterns=args.forbid_pattern or (),
        clamp_5p=args.clamp_5p,
        clamp_3p=args.clamp_3p,
        primer_3p=args.primer_3p,
        sharpen_sigma_mult=args.sharpen_sigma,
        sharpen_cap_mult=args.sharpen_cap,
        seed=args.seed,
        device=args.device,
        hazard_identity=args.hazard_identity,
        chem_map=args.chem_map,
        stem_len=st_len,
        min_loop=args.min_loop,
        unique=args.unique,
    )
    _write_probes_csv(probes, args.out, prefix="focused")
    print(f"Wrote {len(probes):,} focused probes to {args.out}")
    print(json.dumps(cal, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gkmpbm",
        description="General-alphabet thermodynamic PBM modeling & de Bruijn array design.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_du = sub.add_parser("design-universal", help="Generate Eulerian or constrained base-q PBM arrays.")
    p_du.add_argument("--mode", choices=("eulerian", "constrained"), default="constrained")
    p_du.add_argument("--alphabet", default=MOD_5MC_ALPHABET)
    p_du.add_argument("--comp", default=None, help="Comma-separated reverse-complement involution.")
    p_du.add_argument("--order", type=int, default=7)
    p_du.add_argument("--var-len", type=int, default=25)
    p_du.add_argument("--n-probes", type=int, default=47061)
    p_du.add_argument("--max-homopolymer", type=int, default=3, help="Max allowed homopolymer run (-1 to disable).")
    p_du.add_argument("--stem-len", type=int, default=6, help="Min internal RC stem length to repair (0/-1 to disable).")
    p_du.add_argument("--min-loop", type=int, default=3)
    p_du.add_argument("--clamp-5p", default="GCG")
    p_du.add_argument("--clamp-3p", default="GCG")
    p_du.add_argument("--primer-3p", default="")
    p_du.add_argument("--seed", type=int, default=42)
    p_du.add_argument("--hazard-identity", choices=HAZARD_IDENTITIES, default="symbol", help="Judge homopolymer/stem hazards on alphabet symbols ('symbol', default) or on the chemical bases of the synthesised strand ('chemical'; see --chem-map).")
    p_du.add_argument("--chem-map", default=None, help="One chemical base per alphabet symbol, e.g. ACCGGT for ACMWGT (the default for that alphabet: M is a cytosine, W is a guanine).")
    p_du.add_argument(
        "--max-repair-iters",
        type=int,
        default=12,
        help="Substitution attempts per violating probe in constrained mode (raise it for --hazard-identity chemical).",
    )
    p_du.add_argument(
        "--require-full-cycle",
        action="store_true",
        help="In constrained mode, error if --n-probes is smaller than one complete Eulerian cycle.",
    )
    p_du.add_argument("--out", required=True)
    p_du.set_defaults(func=_cmd_design_universal)

    p_au = sub.add_parser("audit", help="Audit k-mer coverage, uniqueness, homopolymers, and internal stems.")
    p_au.add_argument("--input", required=True)
    p_au.add_argument("--seq-col", default="seq")
    p_au.add_argument("--alphabet", default=MOD_5MC_ALPHABET)
    p_au.add_argument("--comp", default=None)
    p_au.add_argument("--var-start", type=int, default=None)
    p_au.add_argument("--var-end", type=int, default=None)
    p_au.add_argument("--max-homopolymer", type=int, default=3, help="Max allowed homopolymer run (-1 to disable).")
    p_au.add_argument("--stem-len", type=int, default=6, help="Min internal RC stem length to check (0/-1 to disable).")
    p_au.add_argument("--min-loop", type=int, default=3)
    p_au.add_argument("--forbid-pattern", action="append", default=[], help="Optional literal forbidden motif (+ RC) to check.")
    p_au.add_argument("--kmer-sizes", default="6,7", help="Comma-separated k values for the coverage statistics.")
    p_au.add_argument("--chem-map", default=None, help="One chemical base per alphabet symbol, e.g. ACCGGT for ACMWGT (the default for that alphabet: M is a cytosine, W is a guanine). The audit always reports both symbol-level and chemical-level hazard rates.")
    p_au.set_defaults(func=_cmd_audit)

    p_ft = sub.add_parser("fit", help="Fit OccupancyGkmModel (or linear QaryPrimalGkmModel) on PBM CSV.")
    p_ft.add_argument("--csv", required=True)
    p_ft.add_argument("--seq-col", default="seq")
    p_ft.add_argument("--y-col", default="y")
    p_ft.add_argument("--trim-5p", type=int, default=0)
    p_ft.add_argument("--trim-3p", type=int, default=0)
    p_ft.add_argument("--alphabet", default=DNA4_ALPHABET)
    p_ft.add_argument("--comp", default=None)
    p_ft.add_argument("--l", type=int, default=11)
    p_ft.add_argument("--k", type=int, default=7)
    p_ft.add_argument(
        "--lam",
        type=float,
        default=None,
        help=(
            "Penalty strength; its scale depends on the model. Default 200 for the occupancy model "
            "(weight decay on the gapped k-mer weights) and 1e4 with --linear (ridge penalty)."
        ),
    )
    p_ft.add_argument("--steps", type=int, default=320)
    p_ft.add_argument("--linear", action="store_true")
    p_ft.add_argument(
        "--basis-mode",
        choices=BASIS_MODES + ("span_anchored",),
        default="span_anchored",
        help=(
            "Gapped k-mer template set: gkm (all), left_anchored (first position kept) or full_span (first "
            "and last kept). The legacy name span_anchored means left_anchored for ACGT DNA and full_span "
            "for other alphabets."
        ),
    )
    p_ft.add_argument(
        "--no-standardize-y",
        action="store_true",
        help="Occupancy model only: fit y in its raw units instead of standardising it first (legacy behaviour).",
    )
    p_ft.add_argument(
        "--y-transform",
        choices=RESPONSE_TRANSFORMS,
        default="none",
        help="Optional pre-fit response transformation (e.g. asinh, shifted_log, log1p, rank_normal).",
    )
    p_ft.add_argument(
        "--y-clip-quantiles",
        default=None,
        help="Optional 'LO,HI' quantile pair to winsorize y before transforming (e.g. '0.0,0.999').",
    )
    p_ft.add_argument(
        "--asinh-cofactor",
        type=float,
        default=None,
        help="Optional positive cofactor for --y-transform asinh (defaults to robust MAD dispersion).",
    )
    p_ft.add_argument("--device", default=None)
    p_ft.add_argument("--save-model", default=None)
    p_ft.add_argument("--out-preds", default=None)
    p_ft.add_argument("--top-lmers", type=int, default=10, help="Print top N l-mers (0 to disable).")
    p_ft.add_argument("--score-motifs", default=None)
    p_ft.set_defaults(func=_cmd_fit)

    p_df = sub.add_parser(
        "design-focused",
        help="Design KL-calibrated focused DNA or modified-base (e.g. 6-letter 5mC) PBM library.",
    )
    p_df.add_argument("--model", required=True)
    p_df.add_argument("--n-probes", type=int, default=10000)
    p_df.add_argument("--var-len", type=int, default=36)
    p_df.add_argument("--kl-nats", type=float, default=5.0)
    p_df.add_argument(
        "--gc",
        type=float,
        default=None,
        help=(
            "Target GC fraction. Default: 0.5 for 4-letter ACGT DNA, none for other alphabets. GC targeting "
            "exists for ACGT only (an explicit value with another alphabet is an error); -1 disables it."
        ),
    )
    p_df.add_argument(
        "--max-homopolymer",
        type=int,
        default=None,
        help="Max allowed homopolymer run (default: 4 for q=4, 3 for q>=6; -1 to disable).",
    )
    p_df.add_argument("--forbid-pattern", action="append", default=[])
    p_df.add_argument("--clamp-5p", default="")
    p_df.add_argument("--clamp-3p", default="")
    p_df.add_argument("--primer-3p", default="")
    p_df.add_argument("--sharpen-sigma", type=float, default=2.0)
    p_df.add_argument("--sharpen-cap", type=float, default=4.0)
    p_df.add_argument("--seed", type=int, default=42)
    p_df.add_argument("--device", default=None)
    p_df.add_argument("--hazard-identity", choices=HAZARD_IDENTITIES, default="symbol", help="Judge homopolymer/stem hazards on alphabet symbols ('symbol', default) or on the chemical bases of the synthesised strand ('chemical'; see --chem-map).")
    p_df.add_argument("--chem-map", default=None, help="One chemical base per alphabet symbol, e.g. ACCGGT for ACMWGT (the default for that alphabet: M is a cytosine, W is a guanine).")
    p_df.add_argument("--stem-len", type=int, default=None, help="Optional min internal RC stem length (e.g. 6) to filter out via batch rejection sampling (0/-1 disables).")
    p_df.add_argument("--min-loop", type=int, default=3, help="Minimum loop length when --stem-len is set.")
    p_df.add_argument("--unique", action="store_true", help="Deduplicate exact probes during sampling.")
    p_df.add_argument("--out", required=True)
    p_df.set_defaults(func=_cmd_design_focused)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
