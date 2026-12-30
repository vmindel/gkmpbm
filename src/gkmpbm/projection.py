"""Pure-PyTorch gapped k-mer projections that share partial sums between templates.

A gapped k-mer template keeps ``k`` of the ``l`` positions of an l-mer. With the l-mer table viewed
as a ``(q,) * l`` tensor (position 0 = most significant digit), the two projections are

    adjoint  M c    : for every template, sum ``c`` over the positions the template ignores
    forward  M^T w  : broadcast every template's ``(q,) * k`` weights back over the ignored positions

Doing this template by template costs ``n_templates * q**l`` element operations. Templates overlap
heavily, so :class:`SubsetSumProjector` arranges them in a tree keyed by the set of positions still
present and removes (adjoint) or re-inserts (forward) one position per tree edge. Every partial sum
is then computed once and reused; at ``q=4, l=11, k=7`` with 210 templates the element work drops
from 881M to 95M. The two directions are exact transposes of each other, work for any alphabet size
``q``, on any device and dtype, and need no compiled kernels.
"""

from __future__ import annotations

from typing import Sequence

import torch

__all__ = ["SubsetSumProjector", "get_projector", "short_motif_marginals"]


class SubsetSumProjector:
    """Exact ``M c`` and ``M^T w`` for a fixed set of gapped k-mer templates.

    Args:
        q: Alphabet size.
        l: l-mer width.
        kept_list: One tuple of kept positions (ascending, 0 = most significant digit) per template.
            All templates must keep the same number of positions ``k``.

    The k-mer index of a template is the base-``q`` number formed by its kept positions in ascending
    order (first kept position most significant), which is the convention used by both the 2-bit
    DNA path and the general base-``q`` path of this package.
    """

    def __init__(self, q: int, l: int, kept_list: Sequence[Sequence[int]]) -> None:
        self.q = int(q)
        self.l = int(l)
        self.kept_list: list[tuple[int, ...]] = [tuple(int(a) for a in kept) for kept in kept_list]
        if len(self.kept_list) == 0:
            raise ValueError("kept_list must contain at least one template.")
        ks = {len(kept) for kept in self.kept_list}
        if len(ks) != 1:
            raise ValueError(f"All templates must keep the same number of positions, got sizes {sorted(ks)}.")
        self.k = ks.pop()
        for kept in self.kept_list:
            if list(kept) != sorted(set(kept)) or kept[0] < 0 or kept[-1] >= self.l:
                raise ValueError(f"Template {kept} must be strictly ascending positions in [0, {self.l}).")
        if len(set(self.kept_list)) != len(self.kept_list):
            raise ValueError("kept_list contains duplicate templates.")
        self.n_masks = len(self.kept_list)
        self.n_kmers = self.q**self.k
        self.n_lmers = self.q**self.l
        self.root: tuple[int, ...] = tuple(range(self.l))

        # Tree over position subsets: the parent of a node re-inserts its largest missing position.
        # `order` lists (node, parent, dim of the re-inserted position inside parent), parents first.
        self.order: list[tuple[tuple[int, ...], tuple[int, ...], int]] = []
        seen: set[tuple[int, ...]] = {self.root}

        def need(axes: tuple[int, ...]) -> None:
            if axes in seen:
                return
            present = set(axes)
            add = max(a for a in self.root if a not in present)
            parent = tuple(sorted(axes + (add,)))
            need(parent)
            self.order.append((axes, parent, parent.index(add)))
            seen.add(axes)

        for kept in self.kept_list:
            need(kept)

        leaves = set(self.kept_list)
        last_use: dict[tuple[int, ...], int] = {}
        for i, (_, parent, _) in enumerate(self.order):
            last_use[parent] = i
        # After edge i, these intermediate nodes are no longer needed by the adjoint pass.
        self._free_after: list[tuple[tuple[int, ...], ...]] = [() for _ in self.order]
        for node, i in last_use.items():
            if node not in leaves and node != self.root:
                self._free_after[i] = self._free_after[i] + (node,)
        self.element_work = sum(self.q ** len(parent) for _, parent, _ in self.order)

    def adjoint(self, c: torch.Tensor) -> torch.Tensor:
        """Return ``M c`` of shape ``(n_masks, q**k)`` for an l-mer table ``c`` of ``q**l`` entries."""
        if c.numel() != self.n_lmers:
            raise ValueError(f"Expected c.numel() == {self.n_lmers}, got {c.numel()}.")
        nodes: dict[tuple[int, ...], torch.Tensor] = {self.root: c.reshape((self.q,) * self.l)}
        for i, (axes, parent, dim) in enumerate(self.order):
            nodes[axes] = nodes[parent].sum(dim=dim)
            for dead in self._free_after[i]:
                del nodes[dead]
        out = torch.empty((self.n_masks, self.n_kmers), dtype=c.dtype, device=c.device)
        for m, kept in enumerate(self.kept_list):
            out[m] = nodes[kept].reshape(self.n_kmers)
        return out

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        """Return ``M^T w`` of shape ``(q**l,)`` for template weights ``w`` of shape ``(n_masks, q**k)``."""
        if w.ndim != 2 or w.shape[0] != self.n_masks or w.shape[1] != self.n_kmers:
            raise ValueError(
                f"Expected w of shape ({self.n_masks}, {self.n_kmers}), got {tuple(w.shape)}."
            )
        q = self.q
        nodes: dict[tuple[int, ...], torch.Tensor] = {
            kept: w[m].reshape((q,) * self.k) for m, kept in enumerate(self.kept_list)
        }
        owned: set[tuple[int, ...]] = set()  # nodes whose tensor is a private buffer (safe to add_ into)
        for axes, parent, dim in reversed(self.order):
            child = nodes.pop(axes).unsqueeze(dim)
            if parent in nodes:
                if parent in owned:
                    nodes[parent].add_(child)
                else:
                    nodes[parent] = nodes[parent] + child
                    owned.add(parent)
            else:
                nodes[parent] = child.expand([q] * len(parent)).clone()
                owned.add(parent)
        root = nodes[self.root]
        if self.root not in owned:  # k == l: the single template is the l-mer table itself
            root = root.clone()
        return root.reshape(self.n_lmers)


_PROJECTOR_CACHE: dict[tuple, SubsetSumProjector] = {}


def get_projector(q: int, l: int, kept_list: Sequence[Sequence[int]]) -> SubsetSumProjector:
    """Return a cached :class:`SubsetSumProjector` for ``(q, l, kept_list)``."""
    key = (int(q), int(l), tuple(tuple(int(a) for a in kept) for kept in kept_list))
    proj = _PROJECTOR_CACHE.get(key)
    if proj is None:
        proj = SubsetSumProjector(q, l, key[2])
        _PROJECTOR_CACHE[key] = proj
    return proj


def short_motif_marginals(table: torch.Tensor, q: int, l: int, m: int) -> torch.Tensor:
    """Exact flank-marginalised score of every length-``m`` motif (``m < l``) under an l-mer table.

    For a motif placed at each of the ``l - m + 1`` offsets inside an l-mer window, average ``table``
    over all ``q**(l - m)`` choices of the remaining positions, then sum over the offsets:

        out[motif] = sum_{offset} mean_{flanks} table[flank_left + motif + flank_right]

    ``table`` holds ``q**l`` entries with position 0 as the most significant base-``q`` digit; the
    result holds ``q**m`` entries indexed the same way. No strings are built and nothing is sampled:
    the cost is ``l - m + 1`` reductions over the table. The reduction runs in float64 for tables up
    to ``2**26`` entries and in the table's own dtype above that.
    """
    if not (1 <= m < l):
        raise ValueError(f"Expected 1 <= m < l, got m={m}, l={l}.")
    if table.numel() != q**l:
        raise ValueError(f"Expected a table of q**l = {q**l} entries, got {table.numel()}.")
    t = table.detach()
    if t.numel() <= (1 << 26):
        t = t.double()
    t = t.reshape((q,) * l)
    total = torch.zeros((q,) * m, dtype=t.dtype, device=t.device)
    for pad_l in range(l - m + 1):
        axes = tuple(range(pad_l)) + tuple(range(pad_l + m, l))
        total += t.mean(dim=axes)
    return total.reshape(-1)


def motif_codes(digits: torch.Tensor, q: int) -> torch.Tensor:
    """Base-``q`` integer codes (position 0 most significant) for an ``(N, m)`` digit tensor."""
    d = digits.long()
    code = torch.zeros(d.shape[0], dtype=torch.long, device=d.device)
    for p in range(d.shape[1]):
        code = code * q + d[:, p]
    return code
