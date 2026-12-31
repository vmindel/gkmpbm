"""Command-line interface for gkmpbm (universal, constrained, and focused PBM design & modeling)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .chip import AGILENT_FORMATS, IDT_MOD_CODES, ORDER_VENDORS, assemble_chip, export_order
from .interpret import INTERPRET_OUTPUTS, energy_matrix, ism, modification_scan
from .lmer_table import BASIS_MODES, RESPONSE_TRANSFORMS, PrimalGkmModel, load_checkpoint, transform_response
from .pbm import (
    DNA4_ALPHABET,
    DNA4_COMP,
    HAZARD_IDENTITIES,
    MOD_5MC_ALPHABET,
    MOD_5MC_COMP,
    BiophysicalPwmBaseline,
    OccupancyGkmModel,
    QaryPrimalGkmModel,
    audit_pbm_probes,
    design_constrained_mod_upbm_probes,
    design_focused_pbm_probes,
    generate_qary_eulerian_debruijn,
    slice_debruijn_to_probes,
    universal_probes_per_cycle,
)
from .scan import normalize_pbm_slide, read_scan
from .validation import FIT_SELECT_METRICS, fit_cv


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
        "BiophysicalPwmBaseline": BiophysicalPwmBaseline,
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


def _parse_lam(arg: str | None) -> float | str | None:
    if arg is None:
        return None
    if str(arg).strip().lower() == "auto":
        return "auto"
    return float(arg)


def _int_or_auto(arg: str | None) -> int | str | None:
    if arg is None:
        return None
    return "auto" if str(arg).strip().lower() == "auto" else int(arg)


def _jsonable(obj):
    """Plain Python containers and numbers, so that summaries print with strict JSON."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    return obj


def _read_probe_input(path: str | Path, seq_col: str = "seq") -> pd.DataFrame | list[str]:
    """A table with a ``seq`` column if the file has a header naming ``seq_col``, else one sequence per line (or FASTA)."""
    p = Path(path)
    raw_lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    non_comment = [ln for ln in raw_lines if not ln.startswith("#")]
    if not non_comment:
        raise ValueError(f"No sequences found in {p}.")
    if p.suffix.lower() in (".fa", ".fasta") or non_comment[0].startswith(">"):
        records: list[str] = []
        buf: list[str] = []
        for ln in non_comment:
            if ln.startswith(">"):
                if buf:
                    records.append("".join(buf))
                    buf = []
            else:
                buf.append(ln)
        if buf:
            records.append("".join(buf))
        if not records:
            raise ValueError(f"No sequences found in {p}.")
        return records
    first = non_comment[0]
    sep = "\t" if "\t" in first else ","
    header = [tok.strip().strip('"') for tok in first.split(sep)]
    if seq_col in header:
        table = pd.read_csv(p, sep=sep, comment="#")
        return table.rename(columns={seq_col: "seq"}) if seq_col != "seq" else table
    return non_comment


def _read_seq_list(path: str | Path, seq_col: str = "seq") -> list[str]:
    got = _read_probe_input(path, seq_col)
    return got["seq"].astype(str).tolist() if isinstance(got, pd.DataFrame) else got


def _use_headless_backend():
    from .plotting import _mpl

    matplotlib, plt = _mpl()
    matplotlib.use("Agg")
    return plt


def _opt_int_none(val: int | None, *, disable_zero: bool = False) -> int | None:
    if val is None:
        return None
    iv = int(val)
    if iv == -1 or (disable_zero and iv == 0):
        return None
    if iv < 0 or (not disable_zero and iv == 0):
        allowed = "0 or -1" if disable_zero else "-1"
        raise ValueError(f"Expected a positive integer or {allowed} to disable, got {val!r}.")
    return iv


def _read_table(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    name = p.name.lower()
    sep = "\t" if (".tsv" in name or name.endswith((".txt", ".txt.gz"))) else ","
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
    seqs = _read_seq_list(p, args.seq_col)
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
        mod_symbols=args.mod_symbols,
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
    y = df[args.y_col].to_numpy(dtype="float64")
    clip_q = _parse_clip_quantiles(args.y_clip_quantiles)

    lam_arg = _parse_lam(args.lam)
    if args.lam_grid is not None:
        lam_grid = [float(x) for x in args.lam_grid.split(",") if x.strip()]
        if not lam_grid:
            raise ValueError(f"--lam-grid expects comma-separated numbers, got {args.lam_grid!r}.")
    else:
        lam_grid = None
    if lam_grid is not None and lam_arg is not None:
        raise ValueError("Pass either --lam or --lam-grid, not both.")
    validate = args.val_frac is not None or args.cv_folds is not None or lam_arg == "auto" or lam_grid is not None
    if args.val_frac is not None and args.cv_folds is not None:
        raise ValueError("Pass either --val-frac (one held-out split) or --cv-folds (K-fold), not both.")
    if args.no_refit and not validate:
        raise ValueError("--no-refit requires held-out validation (--val-frac, --cv-folds, --lam auto, or --lam-grid).")
    plt = _use_headless_backend() if args.diagnostics_plot else None

    fit_kw: dict[str, object] = dict(
        y_transform=args.y_transform, y_clip_quantiles=clip_q, asinh_cofactor=args.asinh_cofactor
    )
    if args.linear:
        default_lam = _DEFAULT_LAM_LINEAR
        model = QaryPrimalGkmModel(
            q=q, l=args.l, k=args.k, alphabet=alpha, comp=comp, basis_mode=args.basis_mode, device=args.device
        )
        fit_fn = model.fit_ridge
    else:
        default_lam = _DEFAULT_LAM_OCCUPANCY
        model = OccupancyGkmModel(
            q=q, l=args.l, k=args.k, alphabet=alpha, comp=comp, basis_mode=args.basis_mode, device=args.device
        )
        fit_fn = model.fit
        fit_kw.update(n_steps=args.steps, standardize_y=not args.no_standardize_y)

    held_out: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    if validate:
        lam_use = lam_grid if lam_grid is not None else (default_lam if lam_arg is None else lam_arg)
        cv = fit_cv(
            model,
            seqs,
            y,
            lam=lam_use,
            val_frac=0.2 if args.val_frac is None else args.val_frac,
            n_folds=args.cv_folds,
            seed=args.val_seed,
            select_by=args.select_by,
            refit=not args.no_refit,
            kmer_k=_int_or_auto(args.kmer_k),
            return_predictions=True,
            **fit_kw,
        )
        held_out = (cv.pop("val_index"), cv.pop("val_y"), cv.pop("val_pred"))
        info = dict(cv.pop("final_fit"))
        print(f"Held-out validation: {json.dumps(_jsonable(cv), indent=2)}")
        if "overfit_gap" in cv and cv["overfit_gap"] is not None and float(cv["overfit_gap"]) > 0.15:
            print(
                f"Note: training r exceeds held-out r by {float(cv['overfit_gap']):.2f}; the model fits the training "
                "probes much better than new ones. Try a larger --lam (or --lam auto)."
            )
    else:
        lam_val = default_lam if lam_arg is None else float(lam_arg)
        if not math.isfinite(lam_val) or lam_val < 0.0:
            raise ValueError(f"--lam must be finite and non-negative, got {lam_val!r}.")
        info = fit_fn(seqs, y, lam=lam_val, **fit_kw)

    print(f"Fit complete ({model.__class__.__name__}, q={q}, l={args.l}, k={args.k}): {json.dumps(_jsonable(info))}")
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
        if held_out is not None:
            h_idx, _, h_pred = held_out
            if args.no_refit:
                in_val = np.zeros(len(seqs), dtype=bool)
                in_val[np.asarray(h_idx, dtype=np.int64)] = True
                out_df["in_val"] = in_val
            elif len(h_idx) == len(seqs):
                oof = np.empty(len(seqs), dtype=np.float64)
                oof[np.asarray(h_idx, dtype=np.int64)] = np.asarray(h_pred, dtype=np.float64)
                out_df["pred_oof"] = oof
        out_df.to_csv(out_p, index=False)
        print(f"Wrote predictions to {out_p}")
    if args.diagnostics_plot:
        from .plotting import plot_fit_diagnostics

        assert plt is not None
        if held_out is not None:
            idx, y_val, pred_val = held_out
            fig, diag = plot_fit_diagnostics(
                model, [seqs[int(i)] for i in idx], y_val, pred=pred_val, kmer_k=_int_or_auto(args.kmer_k),
                title="Held-out probes (predicted by a model that did not see them)", path=args.diagnostics_plot,
            )
        else:
            fig, diag = plot_fit_diagnostics(
                model, seqs, y, kmer_k=_int_or_auto(args.kmer_k),
                title="Training probes (no held-out split: add --val-frac 0.2)", path=args.diagnostics_plot,
            )
        plt.close(fig)
        print(f"Wrote diagnostics figure to {args.diagnostics_plot}: {json.dumps(_jsonable(diag))}")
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
    if isinstance(model, BiophysicalPwmBaseline):
        raise ValueError(
            "design-focused requires a gapped k-mer l-mer table model (OccupancyGkmModel, "
            "QaryPrimalGkmModel, or PrimalGkmModel), not BiophysicalPwmBaseline."
        )
    model_q = 4 if isinstance(model, PrimalGkmModel) else int(model.q)
    if args.max_homopolymer is None:
        max_hp = 3 if model_q >= 6 else 4
    else:
        max_hp = _opt_int_none(args.max_homopolymer, disable_zero=False)

    if args.gc is None:
        target_gc: float | str | None = "auto"   # 0.5 for ACGT DNA, no GC target otherwise
    elif args.gc == -1:
        target_gc = None
    elif args.gc < 0:
        raise ValueError(f"--gc must be in (0, 1) or -1 to disable, got {args.gc!r}.")
    else:
        target_gc = float(args.gc)               # chemical G+C on a modified-base alphabet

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
        target_mod_frac=args.mod_frac,
        mod_symbols=args.mod_symbols,
    )
    _write_probes_csv(probes, args.out, prefix="focused")
    print(f"Wrote {len(probes):,} focused probes to {args.out}")
    print(json.dumps(_jsonable(cal), indent=2))


def _parse_mod_codes(items: Sequence[str]) -> dict[str, str | tuple[str, ...]] | None:
    """--mod-code M=5mC | M=/5Me-dC/,/iMe-dC/,/3Me-dC/ | W=G"""
    if not items:
        return None
    out: dict[str, str | tuple[str, ...]] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--mod-code expects SYMBOL=CODE, got {item!r}.")
        sym, code = item.split("=", 1)
        if code in IDT_MOD_CODES:
            out[sym.strip().upper()] = IDT_MOD_CODES[code]
        elif "," in code:
            out[sym.strip().upper()] = tuple(c.strip() for c in code.split(","))
        else:
            out[sym.strip().upper()] = code.strip()
    return out


def _cmd_export_order(args: argparse.Namespace) -> None:
    alpha = args.alphabet.upper()
    comp = _resolve_comp(alpha, args.comp)
    probes = _read_probe_input(args.input, args.seq_col)
    sized = args.chip_format is not None or args.n_features is not None
    n_negative = _int_or_auto(args.n_negative)
    if n_negative is None:
        n_negative = "auto" if sized else 0
    model = _load_any_model(args.model, device=args.device) if args.model else None
    chip, summary = assemble_chip(
        probes,
        chip_format=args.chip_format,
        n_features=args.n_features,
        n_replicates=args.replicates,
        alphabet=alpha,
        comp=comp,
        chem_map=args.chem_map,
        var_start=args.var_start,
        var_end=args.var_end,
        n_negative=n_negative,
        negative_controls=_read_seq_list(args.negative_controls, args.seq_col) if args.negative_controls else None,
        positive_sites=args.positive_site or None,
        positive_controls=_read_seq_list(args.positive_controls, args.seq_col) if args.positive_controls else None,
        positive_positions=args.positive_positions,
        control_replicates=args.control_replicates,
        model=model,
        model_input=args.model_input,
        max_homopolymer=_opt_int_none(args.max_homopolymer),
        stem_len=_opt_int_none(args.stem_len, disable_zero=True),
        min_loop=args.min_loop,
        forbidden_patterns=args.forbid_pattern or (),
        fill=args.fill,
        layout=args.layout,
        seed=args.seed,
        id_prefix=args.id_prefix,
    )
    order = export_order(
        chip,
        args.out,
        vendor=args.vendor,
        alphabet=alpha,
        comp=comp,
        chem_map=args.chem_map,
        strands=args.strands,
        hairpin_loop=args.hairpin_loop,
        mod_codes=_parse_mod_codes(args.mod_code),
        project_modified=args.project_modified,
        scale=args.scale,
        purification=args.purification,
    )
    if args.out_chip:
        out_chip = Path(args.out_chip)
        out_chip.parent.mkdir(parents=True, exist_ok=True)
        chip.to_csv(out_chip, index=False)
        print(f"Wrote the feature table ({len(chip):,} features) to {out_chip}; keep it for `gkmpbm read-scan --probe-map`.")
    print(f"Wrote {order['n_rows']:,} order rows to {', '.join(order['files'])}")
    print(json.dumps(_jsonable({"chip": summary, "order": order}), indent=2))


def _cmd_read_scan(args: argparse.Namespace) -> None:
    def _col(arg: str | None):
        return int(arg) if arg is not None and arg.strip().isdigit() else arg

    scan = read_scan(args.scan, fmt=args.format)
    dna_scan = read_scan(args.dna_scan, fmt=args.format) if args.dna_scan else None
    probe_map = _read_table(args.probe_map) if args.probe_map else None
    if probe_map is not None and args.map_id_col != "probe_id":
        if args.map_id_col not in probe_map.columns:
            raise ValueError(f"--map-id-col {args.map_id_col!r} not in probe_map columns: {list(probe_map.columns)}.")
        if "probe_id" in probe_map.columns:
            probe_map = probe_map.drop(columns=["probe_id"])
        probe_map = probe_map.rename(columns={args.map_id_col: "probe_id"})
    if probe_map is not None and args.map_seq_col != "seq":
        if args.map_seq_col not in probe_map.columns:
            raise ValueError(f"--map-seq-col {args.map_seq_col!r} not in probe_map columns: {list(probe_map.columns)}.")
        if "seq" in probe_map.columns:
            probe_map = probe_map.drop(columns=["seq"])
        probe_map = probe_map.rename(columns={args.map_seq_col: "seq"})
    table, summary = normalize_pbm_slide(
        scan,
        dna_scan=dna_scan,
        probe_map=probe_map,
        signal=_col(args.signal),
        background=None if args.no_background else "auto",
        dna_signal=_col(args.dna_signal),
        dna_background=None if args.no_background else "auto",
        id_col=args.id_col,
        seq_col=args.seq_col,
        alphabet=args.alphabet.upper(),
        block=args.block,
        dna_method=args.dna_method,
        dna_ratio_range=None if args.keep_dna_outliers else (args.dna_ratio_lo, args.dna_ratio_hi),
        detrend=None if args.detrend == "none" else args.detrend,
        detrend_window=args.window,
        drop_flagged=not args.keep_flagged,
        drop_saturated=args.drop_saturated,
        aggregate=None if args.aggregate == "none" else args.aggregate,
        min_spots=args.min_spots,
    )
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_p, index=False)
    print(f"Wrote {len(table):,} rows to {out_p}")
    print(json.dumps(_jsonable(summary), indent=2))


def _cmd_ism(args: argparse.Namespace) -> None:
    if args.mod_scan and not args.seq:
        raise ValueError("--mod-scan needs --seq.")
    if args.mod_scan and args.logo:
        raise ValueError("--logo draws an energy logo; it does not apply to --mod-scan.")
    plt = _use_headless_backend() if (args.plot or args.logo) else None
    model = _load_any_model(args.model, device=args.device)
    use_pw = not args.no_pos_weights
    if args.mod_scan:
        table = modification_scan(
            model, args.seq, context=args.context, output=args.output, chem_map=args.chem_map, use_pos_weights=use_pw
        )
        what = f"Modification scan of {table.attrs['context']} sites"
    elif args.seq:
        table = ism(model, args.seq, output=args.output, use_pos_weights=use_pw)
        what = "In-silico mutagenesis"
    else:
        table = energy_matrix(model, output=args.output)
        what = f"Energy matrix around the top site {table.attrs['site']}"
    print(f"{what} ({table.attrs['output']}, {table.attrs['units']}):")
    if len(table) <= 80:
        print(table.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    elif not args.out:
        print(table.head(40).to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
        print(f"... ({len(table) - 40} more rows; pass --out to write the full table)")
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out_p, index=False)
        print(f"Wrote the table to {out_p}")
    if args.plot or args.logo:
        from .plotting import plot_energy_logo, plot_ism_heatmap, plot_modification_scan

        assert plt is not None
        if args.plot:
            ax = plot_modification_scan(table) if args.mod_scan else plot_ism_heatmap(table)
            Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
            ax.figure.savefig(args.plot, dpi=200, facecolor="#ffffff")
            plt.close(ax.figure)
            print(f"Wrote the heatmap to {args.plot}")
        if args.logo:
            ax = plot_energy_logo(table, chem_map=args.chem_map)
            Path(args.logo).parent.mkdir(parents=True, exist_ok=True)
            ax.figure.savefig(args.logo, dpi=200, facecolor="#ffffff")
            plt.close(ax.figure)
            print(f"Wrote the energy logo to {args.logo}")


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
    p_au.add_argument("--mod-symbols", default=None, help="Symbols counted as modified for mod_frac (default: those that differ from their chemical base, e.g. MW for ACMWGT).")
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
        default=None,
        help=(
            "Penalty strength; its scale depends on the model. Default 200 for the occupancy model "
            "(weight decay on the gapped k-mer weights) and 1e4 with --linear (ridge penalty). 'auto' tries a "
            "grid around that default on held-out probes and refits with the best value."
        ),
    )
    p_ft.add_argument("--lam-grid", default=None, help="Comma-separated penalties to compare on held-out probes, e.g. 50,200,800.")
    p_ft.add_argument(
        "--val-frac",
        type=float,
        default=None,
        help="Hold out this share of the probes (e.g. 0.2), report held-out r, rho, top-1%% precision and k-mer "
        "median correlation, then refit on all probes. Replicate spots of one sequence stay together.",
    )
    p_ft.add_argument("--cv-folds", type=int, default=None, help="K-fold cross-validation instead of one held-out split.")
    p_ft.add_argument("--val-seed", type=int, default=0, help="Seed of the held-out split.")
    p_ft.add_argument("--select-by", choices=FIT_SELECT_METRICS, default="r", help="Held-out metric that picks the penalty.")
    p_ft.add_argument("--no-refit", action="store_true", help="Keep the model fitted on the training part instead of refitting on all probes (single split only).")
    p_ft.add_argument("--kmer-k", default="auto", help="k of the k-mer median metrics (default: auto).")
    p_ft.add_argument(
        "--diagnostics-plot",
        default=None,
        help="Write a diagnostics figure (predicted vs observed, k-mer medians, positional profile) to this file; "
        "with held-out validation it shows the held-out probes. Needs matplotlib.",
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
            "Target G+C fraction of the variable region. Default: 0.5 for 4-letter ACGT DNA, none for other "
            "alphabets. On a modified-base alphabet the value targets the chemical G+C content (C, M, W and G "
            "all count in ACMWGT; a uniform 6-letter design sits near 0.67); -1 disables it."
        ),
    )
    p_df.add_argument(
        "--mod-frac",
        type=float,
        default=None,
        help="Target share of variable-region positions holding a modified symbol, e.g. 0.15 (modified-base "
        "alphabets; a uniform ACMWGT design sits at 1/3).",
    )
    p_df.add_argument("--mod-symbols", default=None, help="Symbols counted as modified for --mod-frac (default: MW for ACMWGT; M counts only the written strand).")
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

    p_eo = sub.add_parser(
        "export-order",
        help="Assemble a chip (replicates, controls, padding) and write a vendor order file.",
    )
    p_eo.add_argument("--input", required=True, help="Designed probes: a CSV/TSV with a sequence column, or one sequence per line.")
    p_eo.add_argument("--seq-col", default="seq")
    p_eo.add_argument("--out", required=True, help="Order file to write.")
    p_eo.add_argument("--out-chip", default=None, help="Also write the feature table (IDs, roles, replicates); needed later by read-scan.")
    p_eo.add_argument("--vendor", choices=ORDER_VENDORS, default="agilent")
    p_eo.add_argument("--alphabet", default=DNA4_ALPHABET)
    p_eo.add_argument("--comp", default=None)
    p_eo.add_argument("--chem-map", default=None)
    p_eo.add_argument("--chip-format", default=None, help=f"Agilent format to fill exactly: {', '.join(AGILENT_FORMATS)}.")
    p_eo.add_argument("--n-features", type=int, default=None, help="Exact number of features (overrides the format's capacity).")
    p_eo.add_argument("--replicates", type=int, default=1, help="Copies of every probe.")
    p_eo.add_argument("--n-negative", default=None, help="Negative controls to generate: a number or 'auto' (default: auto on a sized chip, else 0).")
    p_eo.add_argument("--negative-controls", default=None, help="File with your own negative controls.")
    p_eo.add_argument("--positive-site", action="append", default=[], help="Consensus site to embed as positive control (repeatable).")
    p_eo.add_argument("--positive-controls", default=None, help="File with your own positive-control probes.")
    p_eo.add_argument("--positive-positions", type=int, default=5, help="Offsets at which each positive site is placed.")
    p_eo.add_argument("--control-replicates", type=int, default=None, help="Copies of every control (default: max(replicates, 4)).")
    p_eo.add_argument("--model", default=None, help="Fitted model used to pick the lowest-scoring negatives and a default positive site.")
    p_eo.add_argument("--model-input", choices=("probe", "variable"), default="probe")
    p_eo.add_argument("--var-start", type=int, default=None)
    p_eo.add_argument("--var-end", type=int, default=None)
    p_eo.add_argument("--max-homopolymer", type=int, default=3, help="Longest run in generated controls (-1 to disable).")
    p_eo.add_argument("--stem-len", type=int, default=None, help="Min internal RC stem length forbidden in generated controls (0/-1 to disable).")
    p_eo.add_argument("--min-loop", type=int, default=3)
    p_eo.add_argument("--forbid-pattern", action="append", default=[], help="Forbidden motif (+ RC) in generated controls.")
    p_eo.add_argument("--fill", choices=("replicates", "negative", "none"), default="replicates")
    p_eo.add_argument("--layout", choices=("random", "blocked"), default="random")
    p_eo.add_argument("--seed", type=int, default=0)
    p_eo.add_argument("--id-prefix", default="")
    p_eo.add_argument("--strands", choices=("top", "both", "hairpin"), default="top")
    p_eo.add_argument("--hairpin-loop", default="GAAA")
    p_eo.add_argument("--project-modified", action="store_true", help="Write modified symbols as their chemical bases (agilent / pool).")
    p_eo.add_argument("--mod-code", action="append", default=[], help="Vendor code for a symbol: M=5mC, H=5hmC, W=G, or SYMBOL=5p,internal,3p (repeatable).")
    p_eo.add_argument("--scale", default=None)
    p_eo.add_argument("--purification", default=None)
    p_eo.add_argument("--device", default=None)
    p_eo.set_defaults(func=_cmd_export_order)

    p_rs = sub.add_parser(
        "read-scan",
        help="Normalise a GenePix .gpr or Agilent Feature Extraction file into a (seq, y) table for `fit`.",
    )
    p_rs.add_argument("--scan", required=True, help="Protein-channel scan (.gpr or Agilent FE .txt).")
    p_rs.add_argument("--dna-scan", default=None, help="Separate scan of the DNA (Cy3-dUTP) channel, if any.")
    p_rs.add_argument("--probe-map", default=None, help="Feature table from export-order --out-chip (probe_id, seq).")
    p_rs.add_argument("--map-id-col", default="probe_id")
    p_rs.add_argument("--map-seq-col", default="seq")
    p_rs.add_argument("--format", choices=("auto", "gpr", "agilent"), default="auto")
    p_rs.add_argument("--block", type=int, default=None, help="GPR block (one array of a multi-array slide).")
    p_rs.add_argument("--signal", default=None, help="Protein-channel column or wavelength (e.g. 488).")
    p_rs.add_argument("--dna-signal", default=None, help="DNA-channel column or wavelength (e.g. 532).")
    p_rs.add_argument("--no-background", action="store_true", help="Do not subtract the local background.")
    p_rs.add_argument("--id-col", default=None)
    p_rs.add_argument("--seq-col", default=None)
    p_rs.add_argument("--alphabet", default=DNA4_ALPHABET)
    p_rs.add_argument("--dna-method", choices=("auto", "regression", "ratio", "none"), default="auto")
    p_rs.add_argument("--dna-ratio-lo", type=float, default=0.5)
    p_rs.add_argument("--dna-ratio-hi", type=float, default=2.0)
    p_rs.add_argument("--keep-dna-outliers", action="store_true")
    p_rs.add_argument("--detrend", choices=("ratio", "subtract", "none"), default="ratio")
    p_rs.add_argument("--window", type=int, default=15, help="Side of the spatial-detrending neighbourhood (odd).")
    p_rs.add_argument("--keep-flagged", action="store_true")
    p_rs.add_argument("--drop-saturated", action="store_true")
    p_rs.add_argument("--aggregate", choices=("median", "mean", "none"), default="median")
    p_rs.add_argument("--min-spots", type=int, default=1)
    p_rs.add_argument("--out", required=True)
    p_rs.set_defaults(func=_cmd_read_scan)

    p_is = sub.add_parser(
        "ism",
        help="In-silico mutagenesis, modification scan or energy matrix/logo from a fitted model.",
    )
    p_is.add_argument("--model", required=True)
    p_is.add_argument("--seq", default=None, help="Probe or motif to mutate (default: the model's top l-mer, i.e. its energy matrix).")
    p_is.add_argument("--output", choices=INTERPRET_OUTPUTS, default="auto", help="ddg (kT, energy models), pred (signal) or auto.")
    p_is.add_argument("--mod-scan", action="store_true", help="Scan modification states of every --context site instead of single substitutions.")
    p_is.add_argument("--context", default="CG", help="Site scanned by --mod-scan, in chemical bases (default CG).")
    p_is.add_argument("--chem-map", default=None)
    p_is.add_argument("--out", default=None, help="Write the table as CSV.")
    p_is.add_argument("--plot", default=None, help="Write the heatmap to this image file (needs matplotlib).")
    p_is.add_argument("--logo", default=None, help="Write an energy logo to this image file (needs matplotlib).")
    p_is.add_argument("--no-pos-weights", action="store_true", help="Ignore positional weights when --output pred.")
    p_is.add_argument("--device", default=None)
    p_is.set_defaults(func=_cmd_ism)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
