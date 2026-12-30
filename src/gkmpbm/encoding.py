"""Transition-aligned 2-bit DNA encoding and tangermeme/ledidi channel conversions.

Encoding convention (Purine/Pyrimidine transition-aligned):
    A = 0 (0b00)
    G = 1 (0b01)
    C = 2 (0b10)
    T = 3 (0b11)

Under bitwise XOR `b ^ delta`:
    delta = 0 (0b00): unchanged (identity)
    delta = 1 (0b01): transition (A <-> G, C <-> T; exact ABE/CBE edits)
    delta = 2 (0b10): transversion (A <-> C, G <-> T)
    delta = 3 (0b11): Watson-Crick complement (A <-> T, G <-> C)
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

AGCT_ALPHABET = "AGCT"
ACGT_ALPHABET = "ACGT"

# Involution mapping between (A=0, G=1, C=2, T=3) and (A=0, C=1, G=2, T=3)
AGCT_TO_ACGT = (0, 2, 1, 3)
ACGT_TO_AGCT = (0, 2, 1, 3)

_CHAR_TO_AGCT = np.full(256, 255, dtype=np.uint8)
_CHAR_TO_AGCT[ord("A")] = 0
_CHAR_TO_AGCT[ord("a")] = 0
_CHAR_TO_AGCT[ord("G")] = 1
_CHAR_TO_AGCT[ord("g")] = 1
_CHAR_TO_AGCT[ord("C")] = 2
_CHAR_TO_AGCT[ord("c")] = 2
_CHAR_TO_AGCT[ord("T")] = 3
_CHAR_TO_AGCT[ord("t")] = 3

_AGCT_TO_CHAR = np.frombuffer(b"AGCT", dtype=np.uint8)

_RC_TABLE_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def encode_seq(seq: str) -> np.ndarray:
    """Encode an ACGT DNA string into uint8 array in {0:A, 1:G, 2:C, 3:T}."""
    raw = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    out = _CHAR_TO_AGCT[raw]
    if np.any(out == 255):
        bad_idx = int(np.flatnonzero(out == 255)[0])
        raise ValueError(
            f"Unsupported nucleotide {seq[bad_idx]!r} at index {bad_idx}; expected A/C/G/T."
        )
    return out.copy()


def encode_seqs(
    seqs: Sequence[str],
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.long,
) -> torch.Tensor:
    """Encode equal-length ACGT strings into a (B, L) tensor in {0:A, 1:G, 2:C, 3:T}."""
    if isinstance(seqs, (str, bytes)):
        raise TypeError("encode_seqs expects a sequence of DNA strings, not a single str/bytes; use encode_seq.")
    n = len(seqs)
    if n == 0:
        return torch.empty((0, 0), dtype=dtype, device=device)
    length = len(seqs[0])
    lengths = np.fromiter(map(len, seqs), dtype=np.int64, count=n)
    if not bool((lengths == length).all()):
        i = int(np.flatnonzero(lengths != length)[0])
        raise ValueError(f"Sequence {i} has length {int(lengths[i])}, expected {length}.")
    try:
        raw = np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8)
    except UnicodeEncodeError as exc:
        raise ValueError("Sequences must be ASCII strings over A/C/G/T.") from exc
    arr = _CHAR_TO_AGCT[raw].reshape(n, length)
    if arr.size and int(arr.max()) == 255:
        bad_i, bad_j = (int(x[0]) for x in np.nonzero(arr == 255))
        raise ValueError(
            f"Unsupported nucleotide {seqs[bad_i][bad_j]!r} at index {bad_j} of sequence {bad_i}; expected A/C/G/T."
        )
    return torch.as_tensor(arr, device=device).to(dtype)


def decode_seq(arr: np.ndarray | torch.Tensor) -> str:
    """Decode a 1D array/tensor in {0:A, 1:G, 2:C, 3:T} into a DNA string."""
    if isinstance(arr, torch.Tensor):
        np_arr = arr.detach().cpu().numpy()
    else:
        np_arr = np.asarray(arr)
    if np_arr.ndim != 1:
        raise ValueError(f"Expected 1D sequence array, got shape {np_arr.shape}.")
    if np.any((np_arr < 0) | (np_arr > 3)):
        raise ValueError("Sequence values must be in {0, 1, 2, 3}.")
    return _AGCT_TO_CHAR[np_arr.astype(np.uint8)].tobytes().decode("ascii")


def seqs_to_acgt_onehot(seqs_agct: torch.Tensor) -> torch.Tensor:
    """Convert (..., L) {0:A, 1:G, 2:C, 3:T} indices to (..., 4, L) float32 ACGT one-hot."""
    perm = torch.tensor(AGCT_TO_ACGT, dtype=torch.long, device=seqs_agct.device)
    acgt_idx = perm[seqs_agct.long()]
    ohe = torch.nn.functional.one_hot(acgt_idx, num_classes=4).to(torch.float32)
    return ohe.movedim(-1, -2).contiguous()


def acgt_onehot_to_seqs(ohe_acgt: torch.Tensor) -> torch.Tensor:
    """Convert (..., 4, L) ACGT one-hot tensor to (..., L) int64 {0:A, 1:G, 2:C, 3:T}."""
    if ohe_acgt.ndim < 2 or ohe_acgt.shape[-2] != 4:
        raise ValueError(
            f"Expected (..., 4, L) one-hot tensor, got shape {tuple(ohe_acgt.shape)}."
        )
    acgt_idx = ohe_acgt.argmax(dim=-2)
    perm = torch.tensor(ACGT_TO_AGCT, dtype=torch.long, device=ohe_acgt.device)
    return perm[acgt_idx]


def reverse_complement_seqs(seqs_agct: torch.Tensor) -> torch.Tensor:
    """Return reverse complement of (..., L) {0:A, 1:G, 2:C, 3:T} tensor."""
    return torch.flip(seqs_agct ^ 3, dims=[-1]).contiguous()


def pack_lmers_rolling(
    seqs: torch.Tensor,
    q: int,
    l: int,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Pack every sliding l-mer of (..., L) base-q digit tensors into (..., L - l + 1) integer codes.

    Position 0 of each window is the most significant digit. The codes are built by ``l`` in-place
    rolling updates, so peak memory is one output-sized buffer instead of an ``(..., W, l)`` window
    tensor. ``dtype`` defaults to int32 when ``q**l`` fits and int64 otherwise.
    """
    seq_len = seqs.shape[-1]
    if l < 1:
        raise ValueError(f"l must be >= 1, got {l}.")
    if seq_len < l:
        raise ValueError(f"Sequence length {seq_len} is smaller than l={l}.")
    if dtype is None:
        dtype = torch.int32 if q**l <= 2**31 - 1 else torch.int64
    if dtype == torch.int32 and q**l > 2**31 - 1:
        raise ValueError(f"q**l = {q}**{l} does not fit in int32 l-mer codes.")
    if seqs.dtype == torch.bool or seqs.is_floating_point():
        raise TypeError(f"Expected an integer digit tensor, got dtype {seqs.dtype}.")
    if torch.promote_types(seqs.dtype, dtype) != dtype:
        seqs = seqs.to(dtype)  # e.g. int64 digits into int32 codes: in-place add needs a narrower operand
    n_win = seq_len - l + 1
    out = torch.zeros(seqs.shape[:-1] + (n_win,), dtype=dtype, device=seqs.device)
    for p in range(l):
        out.mul_(q).add_(seqs[..., p : p + n_win])
    return out


def extract_ref_lmers(seqs_agct: torch.Tensor, l: int = 11) -> torch.Tensor:
    """Extract rolling l-mer integer codes aligned to window end position t.

    For t >= l - 1:
        ref_lmers[..., t] = sum_{i=0}^{l-1} seq[..., t - l + 1 + i] * 4**(l - 1 - i)
    where s_{t-l+1} occupies bits [2l-1 : 2l-2] (MSB) and s_t occupies bits [1:0] (LSB).
    Positions t < l - 1 are zero-filled.
    """
    if l < 1 or l > 15:
        raise ValueError(f"l must be in [1, 15] for int32 l-mer packing, got {l}.")
    seq_len = seqs_agct.shape[-1]
    if seq_len < l:
        raise ValueError(f"Sequence length {seq_len} is smaller than l={l}.")
    out = torch.zeros(seqs_agct.shape, dtype=torch.int32, device=seqs_agct.device)
    out[..., l - 1 :] = pack_lmers_rolling(seqs_agct, q=4, l=l, dtype=torch.int32)
    return out


def decode_lmer_agct(code: int, l: int = 11) -> str:
    """Decode a 2-bit AGCT integer l-mer code (MSB first) into an ACGT string."""
    c = int(code)
    return "".join("AGCT"[(c >> (2 * (l - 1 - p))) & 3] for p in range(l))


def rc_lmer_table(
    l: int = 11,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return int32 lookup table of shape (4**l,) mapping each l-mer to its reverse complement."""
    if not (1 <= l <= 15):
        raise ValueError(f"Expected 1 <= l <= 15 for rc_lmer_table, got l={l}.")
    dev = torch.device("cpu") if device is None else torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    key = (l, str(dev))
    cached = _RC_TABLE_CACHE.get(key)
    if cached is not None:
        return cached
    n = 1 << (2 * l)
    mask = n - 1
    u = torch.arange(n, dtype=torch.int64, device=dev)
    comp = u ^ mask
    rc = torch.zeros_like(comp)
    tmp = comp
    for _ in range(l):
        rc = (rc << 2) | (tmp & 3)
        tmp = tmp >> 2
    rc_i32 = rc.to(torch.int32)
    _RC_TABLE_CACHE[key] = rc_i32
    return rc_i32


_RC_TABLE_LONG_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def rc_lmer_table_long(
    l: int = 11,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Cached int64 copy of :func:`rc_lmer_table`, ready for use as a gather index in hot loops."""
    dev = torch.device("cpu") if device is None else torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    key = (l, str(dev))
    cached = _RC_TABLE_LONG_CACHE.get(key)
    if cached is None:
        cached = rc_lmer_table(l, device=dev).long()
        _RC_TABLE_LONG_CACHE[key] = cached
    return cached


def pack_11mers_1bp(seq: str, l: int = 11) -> tuple[np.ndarray, np.ndarray]:
    """Pack every length-l substring of a DNA string into 2-bit AGCT codes.

    Args:
        seq: DNA string of length >= l (case-insensitive).
        l: l-mer width (1 <= l <= 15, default 11).

    Returns:
        codes: (len(seq) - l + 1,) int32 array of 2-bit AGCT codes (A=0, G=1, C=2, T=3)
            with position 0 at MSB and position l-1 at LSB. Invalid windows are 0.
        valid: (len(seq) - l + 1,) bool array, True iff all l bases are A/C/G/T.
    """
    if not (1 <= l <= 15):
        raise ValueError(f"Expected 1 <= l <= 15, got l={l}.")
    raw = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    n = len(raw) - l + 1
    if n <= 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=bool)

    enc = _CHAR_TO_AGCT[raw]
    is_bad = (enc == 255).astype(np.int32)
    csum = np.empty(len(raw) + 1, dtype=np.int32)
    csum[0] = 0
    np.cumsum(is_bad, out=csum[1:])
    valid = (csum[l:] - csum[:-l]) == 0

    enc_safe = np.where(enc == 255, 0, enc).astype(np.int32)
    codes = np.zeros(n, dtype=np.int32)
    for j in range(l):
        codes <<= 2
        codes |= enc_safe[j : j + n]
    codes[~valid] = 0
    return codes, valid
