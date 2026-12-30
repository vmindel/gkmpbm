"""Command-line interface for gkmpbm (universal, constrained, and focused PBM design & modeling)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import pandas as pd
import torch

from .lmer_table import PrimalGkmModel
from .pbm import (
    DNA4_ALPHABET,
    DNA4_COMP,
    MOD_5MC_ALPHABET,
    MOD_5MC_COMP,
    OccupancyGkmModel,
    QaryPrimalGkmModel,
    audit_pbm_probes,
    design_constrained_mod_upbm_probes,
    design_focused_pbm_probes,
    generate_qary_eulerian_debruijn,
    slice_debruijn_to_probes,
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


def _load_any_model(path: str | Path, device: str | None = None):
    ck = torch.load(Path(path), map_location="cpu", weights_only=False)
    cls_name = ck.get("model_class")
    if cls_name == "OccupancyGkmModel":
        return OccupancyGkmModel.load(path, device=device)
    if cls_name == "QaryPrimalGkmModel":
        return QaryPrimalGkmModel.load(path, device=device)
    if cls_name == "PrimalGkmModel":
        return PrimalGkmModel.load(path, device=device)
    raise ValueError(f"Unrecognized model_class {cls_name!r} in {path}.")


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
            max_homopolymer=args.max_homopolymer,
            stem_len=args.stem_len,
            min_loop=args.min_loop,
            clamp_5p=args.clamp_5p,
            clamp_3p=args.clamp_3p,
            seed=args.seed,
        )
        if args.primer_3p:
            probes = [f"{s}{args.primer_3p}" for s in probes]

    _write_probes_csv(probes, args.out, prefix=f"{args.mode}_q{q}_o{args.order}")
    var_start = len(args.clamp_5p)
    var_end = var_start + args.var_len
    stats = audit_pbm_probes(
        probes,
        alphabet=alpha,
        comp=comp,
        var_start=var_start,
        var_end=var_end,
        max_homopolymer=args.max_homopolymer,
        stem_len=args.stem_len,
        min_loop=args.min_loop,
    )
    print(f"Wrote {len(probes):,} probes to {args.out}")
    print(json.dumps(stats, indent=2))


def _cmd_audit(args: argparse.Namespace) -> None:
    alpha = args.alphabet.upper()
    comp = _resolve_comp(alpha, args.comp)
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
        max_homopolymer=args.max_homopolymer,
        stem_len=args.stem_len,
        min_loop=args.min_loop,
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

    if args.linear:
        model = QaryPrimalGkmModel(
            q=q, l=args.l, k=args.k, alphabet=alpha, comp=comp, device=args.device
        )
        info = model.fit_ridge(seqs, y, lam=args.lam)
    else:
        model = OccupancyGkmModel(
            q=q, l=args.l, k=args.k, alphabet=alpha, comp=comp, device=args.device
        )
        info = model.fit(seqs, y, lam=args.lam, n_steps=args.steps)

    print(f"Fit complete ({model.__class__.__name__}, q={q}, l={args.l}, k={args.k}): {json.dumps(info)}")
    if args.save_model:
        model.save(args.save_model)
        print(f"Saved model checkpoint to {args.save_model}")
    if args.out_preds:
        preds = model.predict(seqs).detach().cpu().numpy()
        out_p = Path(args.out_preds)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"seq": seqs, "y": y, "pred": preds}).to_csv(out_p, index=False)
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

    if model_q != 4 and args.gc is not None:
        print(f"Note: --gc={args.gc} is only applied to 4-letter ACGT DNA; ignored for q={model_q}.")
    target_gc = args.gc if model_q == 4 else None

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
    p_du.add_argument("--max-homopolymer", type=int, default=3)
    p_du.add_argument("--stem-len", type=int, default=6)
    p_du.add_argument("--min-loop", type=int, default=3)
    p_du.add_argument("--clamp-5p", default="GCG")
    p_du.add_argument("--clamp-3p", default="GCG")
    p_du.add_argument("--primer-3p", default="")
    p_du.add_argument("--seed", type=int, default=42)
    p_du.add_argument("--out", required=True)
    p_du.set_defaults(func=_cmd_design_universal)

    p_au = sub.add_parser("audit", help="Audit k-mer coverage, homopolymers, and internal stems.")
    p_au.add_argument("--input", required=True)
    p_au.add_argument("--seq-col", default="seq")
    p_au.add_argument("--alphabet", default=MOD_5MC_ALPHABET)
    p_au.add_argument("--comp", default=None)
    p_au.add_argument("--var-start", type=int, default=None)
    p_au.add_argument("--var-end", type=int, default=None)
    p_au.add_argument("--max-homopolymer", type=int, default=3)
    p_au.add_argument("--stem-len", type=int, default=6)
    p_au.add_argument("--min-loop", type=int, default=3)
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
    p_ft.add_argument("--lam", type=float, default=200.0)
    p_ft.add_argument("--steps", type=int, default=320)
    p_ft.add_argument("--linear", action="store_true")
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
    p_df.add_argument("--gc", type=float, default=0.50, help="Target GC fraction (used for q=4 ACGT DNA).")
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
    p_df.add_argument("--out", required=True)
    p_df.set_defaults(func=_cmd_design_focused)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
