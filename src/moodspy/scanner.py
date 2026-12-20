"""Reusable multi-motif scanner."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import _kernels
from ._alphabet import encode_many
from .motifs import DEFAULT_PSEUDOCOUNT, Motif, as_motif_list, check_background, motif_labels
from .thresholds import (
    DEFAULT_PRECISION,
    _check_dp_bounds,
    _check_precision,
    _lookup_pvalues_flat,
    _lookup_tail,
    _resolve_jobs,
    _upper_tail,
    _upper_tails_and_thresholds,
    thresholds_from_p,
)

#: Sequences longer than this are split into pieces scanned in parallel.
SPLIT_LENGTH = 1_000_000

#: Automatic window size: ``(total bases below, w)`` tiers, then the last ``w``.
AUTO_W_TIERS = ((1_000_000, 7), (100_000_000, 9), (None, 10))
#: An automatically chosen window is reduced (not below 7) until its lookup
#: table fits in this many bytes.
AUTO_TABLE_BYTES = 256 * 2**20
_ENTRY_BYTES = 12  # int32 matrix index + float64 window score


class Scanner:
    """Scan many sequences for many motifs on both strands.

    Building a scanner computes thresholds and lookup tables once; it can
    then be reused on any number of sequence sets. Most users should call
    [`moodspy.match_motifs`][moodspy.match_motifs], which wraps this class.

    Parameters
    ----------
    motifs
        Motifs, matrices, a mapping of label -> matrix, or a motif file path.
    background
        A/C/G/T frequencies used both for log-odds scores and for p-values.
        Default uniform.
    p_cutoff
        P-value cutoff used to derive each motif's score threshold.
    thresholds
        Explicit score thresholds (one per motif); overrides ``p_cutoff``.
    w
        Window size of the lookup table (``4**w`` entries), 1 to 12. Affects
        speed and memory, never which hits are found (scores may differ by
        ~1e-15 because columns are summed in a different order). The default
        ``None`` picks it for each call from the amount of sequence: 7 below
        1 Mb, 9 below 100 Mb, 10 above, reduced if the table would exceed
        256 MB. Tables are built on first use and kept.
    pseudocount
        Pseudocount for count / probability matrices.
    log_base
        Base of the log-odds scores reported (2, as in motifmatchr).
    motifmatchr_compat
        Score matrices exactly as motifmatchr does, including its inverted
        background correction (see [`Motif.log_odds`][moodspy.Motif.log_odds]). Only useful to
        reproduce motifmatchr results.
    n_jobs
        Threads to use (``None`` or ``-1`` for all allocated cores).
    """

    def __init__(
        self,
        motifs: Any,
        background: Any = None,
        p_cutoff: float = 5e-5,
        *,
        thresholds: Sequence[float] | None = None,
        w: int | None = None,
        pseudocount: float = DEFAULT_PSEUDOCOUNT,
        log_base: float = 2.0,
        precision: float = DEFAULT_PRECISION,
        motifmatchr_compat: bool = False,
        n_jobs: int | None = None,
        _precompute_tails: bool = False,
    ):
        if w is not None and not 1 <= w <= 12:
            raise ValueError("window size w must be between 1 and 12")
        self.motifs: list[Motif] = as_motif_list(motifs)
        self.labels = motif_labels(self.motifs)
        self.background = np.full(4, 0.25) if background is None else check_background(background)
        self.p_cutoff = p_cutoff
        self.precision = _check_precision(precision)
        self.w = None if w is None else int(w)
        self.n_jobs = _resolve_jobs(n_jobs)
        self.pwms = [
            m.log_odds(self.background, pseudocount, log_base, motifmatchr_compat) for m in self.motifs
        ]
        # forward matrices first, reverse complements second; (length, 4) layout
        mats = [np.ascontiguousarray(p.T) for p in self.pwms]
        mats += [np.ascontiguousarray(p[::-1, ::-1].T) for p in self.pwms]
        self._mats = mats
        self._flat_tails_cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        if thresholds is None:
            precompute = False
            if _precompute_tails:
                est_bytes = sum(
                    int(np.sum(np.ceil((m.max(axis=1) - m.min(axis=1)) * self.precision) + 1)) * 8
                    for m in mats[: len(self.pwms)]
                )
                precompute = est_bytes <= 256 * 2**20
            if precompute:
                tails, thr = _upper_tails_and_thresholds(
                    mats[: len(self.pwms)], p_cutoff, self.background, self.precision, self.n_jobs
                )
                self._flat_tails_cache = _pack_tails(tails)
            else:
                thr = thresholds_from_p(self.pwms, p_cutoff, self.background, self.precision, self.n_jobs)
        else:
            thr = np.asarray(thresholds, dtype=np.float64).ravel()
            if thr.shape != (len(self.pwms),):
                raise ValueError(f"need {len(self.pwms)} thresholds, got {thr.size}")
            self.p_cutoff = None
        self.thresholds = thr
        self._thr = np.concatenate([thr, thr])
        self._mat_len = np.array([m.shape[0] for m in mats], dtype=np.int64)
        self._mat_off = np.zeros(len(mats) + 1, dtype=np.int64)
        np.cumsum(self._mat_len * 4, out=self._mat_off[1:])
        self._mat_flat = np.concatenate([m.ravel() for m in mats])
        # Fast dense path when every valid placement passes threshold regardless of base content
        worst = np.array([m.min(axis=1).sum() for m in mats], dtype=np.float64)
        self._all_pass = bool(
            np.isfinite(worst).all() and np.all(self._thr <= worst - 1e-9)
        )
        self._lock = threading.Lock()
        self._layouts: dict[int, tuple] = {}
        self._table_cache: dict[int, tuple] = {}
        self._min_rem_cache: dict[int, int] = {}
        self._auto_w: dict[int, int] = {}
        if self.w is not None:
            self._table(self.w)

    @property
    def n_motifs(self) -> int:
        return len(self.motifs)

    def __repr__(self) -> str:
        w = "auto" if self.w is None else self.w
        return f"Scanner({self.n_motifs} motifs, p_cutoff={self.p_cutoff}, w={w})"

    # ------------------------------------------------------------------ setup
    def _layout(self, w: int) -> tuple:
        """Window position and verification order of every matrix for ``w``."""
        if w in self._layouts:
            return self._layouts[w]
        bg, n_mat = self.background, len(self._mats)
        wp = np.zeros(n_mat, dtype=np.int64)
        la_order, la_bound, la_off = [], [], [0]
        la0 = np.zeros(n_mat)
        for k, mat in enumerate(self._mats):
            m = mat.shape[0]
            colmax = mat.max(axis=1)
            ed = colmax - mat @ bg
            if m <= w:
                pos, order = 0, np.zeros(0, dtype=np.int64)
            else:
                pos = _window_position(ed, w)
                rest = np.r_[0:pos, pos + w : m]
                order = rest[np.argsort(-ed[rest], kind="stable")]
            wp[k] = pos
            bound = np.cumsum(colmax[order][::-1])[::-1] if order.size else np.zeros(0)
            la_order.append(order)
            la_bound.append(bound)
            la_off.append(la_off[-1] + order.size)
            la0[k] = bound[0] if bound.size else 0.0
        self._layouts[w] = (
            wp, self._mat_len <= w, np.asarray(la_off, dtype=np.int64),
            np.concatenate(la_order).astype(np.int64), np.concatenate(la_bound).astype(np.float64), la0,
        )
        return self._layouts[w]

    def _candidates(self, w: int, store: bool, max_entries: int = 0) -> list[tuple]:
        """Run the table kernel over blocks of matrices, in threads."""
        wp, la0 = self._layout(w)[0], self._layout(w)[5]
        n_mat = len(self._mats)
        n_blocks = 1 if self.n_jobs == 1 else min(n_mat, self.n_jobs * 4)
        edges = np.linspace(0, n_mat, n_blocks + 1).astype(np.int64)
        args = (w, self._mat_flat, self._mat_off, self._mat_len, wp, self._thr, la0, store, max_entries)
        if n_blocks == 1:
            return [_kernels.window_candidates(0, n_mat, *args)]
        with ThreadPoolExecutor(max_workers=self.n_jobs) as pool:
            futures = [
                pool.submit(_kernels.window_candidates, edges[b], edges[b + 1], *args)
                for b in range(n_blocks)
            ]
            return [f.result() for f in futures]

    def _table(self, w: int) -> tuple:
        """``(max_wp, *kernel tables)`` for window size ``w`` (built once)."""
        if w in self._table_cache:
            return self._table_cache[w]
        with self._lock:
            if w not in self._table_cache:
                wp, full, la_off, la_order, la_bound, _ = self._layout(w)
                parts = self._candidates(w, True)
                tab_ptr, tab_mat, tab_score = _kernels.bucket_table(
                    1 << (2 * w), *(np.concatenate([p[i] for p in parts]) for i in range(3))
                )
                self._min_rem_cache[w] = int((self._mat_len - wp).min())
                self._table_cache[w] = (
                    int(wp.max()),
                    tab_ptr, tab_mat, tab_score,
                    self._mat_flat, self._mat_off, self._mat_len, wp, full, self._thr,
                    la_off, la_order, la_bound,
                )
            return self._table_cache[w]

    def _pick_w(self, n_bases: int) -> int:
        """The window size to use for ``n_bases`` of sequence."""
        if self.w is not None:
            return self.w
        tier = next(w for limit, w in AUTO_W_TIERS if limit is None or n_bases < limit)
        if tier in self._auto_w:
            return self._auto_w[tier]
        with self._lock:
            if tier not in self._auto_w:
                w = tier
                while w > 7 and w not in self._table_cache:
                    budget_bytes = AUTO_TABLE_BYTES - 8 * 4**w
                    if budget_bytes <= 0:
                        w -= 1
                        continue
                    max_entries = budget_bytes // _ENTRY_BYTES
                    n_entries = sum(p[3] for p in self._candidates(w, False, max_entries=max_entries))
                    if n_entries <= max_entries:
                        break
                    w -= 1
                self._auto_w[tier] = w
            return self._auto_w[tier]

    # ------------------------------------------------------------------ scanning
    def _prepare(
        self,
        seqs: Sequence[str] | np.ndarray,
        split_length: int,
        encoded: tuple[np.ndarray, np.ndarray] | None = None,
    ):
        if split_length <= 0:
            raise ValueError(f"split_length must be positive, got {split_length}")
        if encoded is not None:
            codes, offsets = encoded
            n_seqs = offsets.shape[0] - 1
        elif isinstance(seqs, np.ndarray):
            codes, offsets = _encode_array(seqs)
            n_seqs = offsets.shape[0] - 1
        else:
            codes, offsets = encode_many(seqs)
            n_seqs = len(seqs)
        # saturating counts: only "at least the motif length" is ever asked
        longest = int(self._mat_len.max())
        dtype = np.uint8 if longest <= 255 else np.uint16 if longest <= 65535 else np.int64
        run = _kernels.valid_runs(codes, offsets, np.empty(codes.shape[0], dtype=dtype))
        if n_seqs == 0:
            units = np.empty((0, 4), dtype=np.int64)
            return codes, offsets, run, units
        lengths = offsets[1:] - offsets[:-1]
        if int(lengths.max()) <= split_length:
            non_empty = lengths > 0
            s_arr = np.flatnonzero(non_empty).astype(np.int64)
            a_arr = offsets[:-1][non_empty]
            e_arr = offsets[1:][non_empty]
            units = np.column_stack((s_arr, a_arr, e_arr, e_arr))
        else:
            units_list = []
            for s in range(n_seqs):
                a, e = int(offsets[s]), int(offsets[s + 1])
                for start in range(a, e, split_length):
                    units_list.append((s, start, min(start + split_length, e), e))
            units = np.array(units_list, dtype=np.int64).reshape(-1, 4)
        return codes, offsets, run, units

    def _chunks(self, units: np.ndarray) -> list[np.ndarray]:
        if self.n_jobs == 1 or len(units) < 2:
            return [units]
        work = units[:, 2] - units[:, 1]
        n_chunks = min(len(units), self.n_jobs * 8)
        bounds = np.searchsorted(np.cumsum(work), np.linspace(0, work.sum(), n_chunks + 1)[1:-1])
        return [c for c in np.split(units, np.unique(bounds)) if len(c)]

    def _run(self, kernel, codes, run, units, *extra):
        """Call ``kernel(codes, run, chunk, w, max_wp, min_rem, *extra, *tables)`` per chunk."""
        chunks = self._chunks(units)
        w = self._pick_w(codes.shape[0])
        max_wp, *tables = self._table(w)
        min_rem = self._min_rem_cache[w]
        tail = (w, max_wp, min_rem, *extra, *tables)
        if len(chunks) == 1:
            return [kernel(codes, run, chunks[0], *tail)]
        with ThreadPoolExecutor(max_workers=self.n_jobs) as pool:
            futures = [pool.submit(kernel, codes, run, c, *tail) for c in chunks]
            return [f.result() for f in futures]

    def _run_dense(self, kernel, codes, run, units):
        chunks = self._chunks(units)
        tail = (self.n_motifs, self._mat_flat, self._mat_off, self._mat_len)
        if len(chunks) == 1:
            return [kernel(codes, run, chunks[0], *tail)]
        with ThreadPoolExecutor(max_workers=self.n_jobs) as pool:
            futures = [pool.submit(kernel, codes, run, c, *tail) for c in chunks]
            return [f.result() for f in futures]

    def scan(
        self,
        seqs: Sequence[str] | np.ndarray,
        *,
        split_length: int = SPLIT_LENGTH,
        _encoded: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> pd.DataFrame:
        """All hits as a DataFrame.

        ``seqs`` may be a DNA string, a sequence of strings, or a pre-encoded
        1-D ``(length,)`` / 2-D ``(n_seqs, length)`` integer array using
        ``A=0, C=1, G=2, T=3`` and ``>= 4`` (or ``< 0``) for invalid/masked
        bases.

        Columns: ``seq`` (sequence index), ``motif`` (label), ``start``,
        ``end`` (0-based, half-open, on the forward strand), ``strand`` and
        ``score``. Rows are sorted by sequence, motif, strand and start.
        """
        if split_length <= 0:
            raise ValueError(f"split_length must be positive, got {split_length}")
        if isinstance(seqs, str):
            seqs = [seqs]
        if _encoded is not None:
            n_seqs = _encoded[1].shape[0] - 1
        elif isinstance(seqs, np.ndarray):
            _check_encoded_array(seqs)
            n_seqs = 1 if seqs.ndim == 1 else seqs.shape[0]
        else:
            n_seqs = len(seqs)
        if n_seqs == 0:
            return pd.DataFrame(
                {
                    "seq": np.empty(0, dtype=np.int64),
                    "motif": pd.Categorical.from_codes(np.empty(0, dtype=np.int64), categories=self.labels),
                    "start": np.empty(0, dtype=np.int64),
                    "end": np.empty(0, dtype=np.int64),
                    "strand": pd.Categorical.from_codes(np.empty(0, dtype=np.int8), categories=["+", "-"]),
                    "score": np.empty(0, dtype=np.float64),
                }
            )
        codes, offsets, run, units = self._prepare(seqs, split_length, encoded=_encoded)
        if self._all_pass and self.w is None:
            parts = self._run_dense(_kernels.dense_positions, codes, run, units)
        else:
            parts = self._run(_kernels.scan_positions, codes, run, units)
        s_idx = np.concatenate([p[0] for p in parts])
        k = np.concatenate([p[1] for p in parts]).astype(np.int64)
        start = np.concatenate([p[2] for p in parts])
        start -= offsets[s_idx]
        score = np.concatenate([p[3] for p in parts])
        n_m = self.n_motifs
        fwd_len = self._mat_len[:n_m]
        span = int(np.diff(offsets).max()) + 1
        if n_seqs * 2 * n_m * span < 2**62:
            # one integer per hit, ordered like (seq, motif, strand, start)
            key = (s_idx * (2 * n_m) + (k % n_m) * 2 + (k >= n_m)) * span + start
            order = np.argsort(key)
            group, start = np.divmod(key[order], span)
            reverse = group & 1
            s_idx, motif = np.divmod(group >> 1, n_m)
        else:
            motif = k % n_m
            reverse = (k >= n_m).astype(np.int64)
            order = np.lexsort((start, reverse, motif, s_idx))
            s_idx, motif, reverse, start = (x[order] for x in (s_idx, motif, reverse, start))
        return pd.DataFrame(
            {
                "seq": s_idx,
                "motif": pd.Categorical.from_codes(motif, categories=self.labels),
                "start": start,
                "end": start + fwd_len[motif],
                "strand": pd.Categorical.from_codes(reverse.astype(np.int8), categories=["+", "-"]),
                "score": score[order],
            }
        )

    def summarize(
        self,
        seqs: Sequence[str] | np.ndarray,
        *,
        split_length: int = SPLIT_LENGTH,
        _encoded: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[sp.csr_matrix, sp.csr_matrix]:
        """Hit counts and best hit score per (sequence, motif), both strands.

        Accepts the same ``seqs`` inputs as [`scan`][moodspy.Scanner.scan],
        including pre-encoded 1-D/2-D integer arrays.

        Returns two ``(n_seqs, n_motifs)`` CSR matrices: integer counts and
        float max scores (absent entries mean no hit).
        """
        if isinstance(seqs, str):
            seqs = [seqs]
        if _encoded is not None:
            n_seqs = _encoded[1].shape[0] - 1
        elif isinstance(seqs, np.ndarray):
            _check_encoded_array(seqs)
            n_seqs = 1 if seqs.ndim == 1 else seqs.shape[0]
        else:
            n_seqs = len(seqs)
        codes, _, run, units = self._prepare(seqs, split_length, encoded=_encoded)
        if self._all_pass and self.w is None:
            parts = self._run_dense(_kernels.dense_summary, codes, run, units)
        else:
            parts = self._run(_kernels.scan_summary, codes, run, units, self.n_motifs)
        s_idx = np.concatenate([p[0] for p in parts])
        mot = np.concatenate([p[1] for p in parts]).astype(np.int64)
        cnt = np.concatenate([p[2] for p in parts])
        best = np.concatenate([p[3] for p in parts])
        shape = (n_seqs, self.n_motifs)
        key = s_idx * self.n_motifs + mot
        if key.size and (np.diff(key) <= 0).any():  # split sequences or unsorted touched: merge pieces
            order = np.argsort(key, kind="stable")
            key, cnt, best = key[order], cnt[order], best[order]
            first = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
            key = key[first]
            cnt = np.add.reduceat(cnt, first)
            best = np.maximum.reduceat(best, first)
        rows, cols = np.divmod(key, self.n_motifs)
        cnt_dtype = np.int64 if (cnt.size and int(cnt.max()) > np.iinfo(np.int32).max) else np.int32
        counts = sp.csr_matrix((cnt.astype(cnt_dtype), (rows, cols)), shape=shape)
        scores = sp.csr_matrix((best, (rows, cols)), shape=shape)
        return counts, scores

    def tracks(
        self,
        seqs: Sequence[str] | np.ndarray,
        *,
        strand: Literal["best", "both", "+", "-"] = "best",
        pvalues: bool = True,
        _encoded: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> pd.DataFrame:
        """Score of every motif at every position (no threshold).

        One row per (sequence, motif, placement) for every placement whose
        window lies inside the sequence and contains only ``ACGT``; the last
        ``length - 1`` positions of each sequence have no row.

        Parameters
        ----------
        seqs
            Sequences to score.
        strand
            ``"best"``: one row per placement with the higher of the two
            strand scores and the strand it came from. ``"both"``: one row
            per strand. ``"+"`` / ``"-"``: that strand only.
        pvalues
            Add a ``pvalue`` column: the upper-tail probability of the
            score under the background, from the same null distribution as
            the thresholds (so ``pvalue <= p_cutoff`` exactly when
            ``score >= threshold``). Both strands use the forward matrix's
            distribution, as the thresholds do. With ``strand="best"`` it
            is the p-value of the better strand, not corrected for taking
            the best of two.

        Returns
        -------
        pandas.DataFrame
            Columns ``seq, motif, start, end, strand, score[, pvalue]``,
            sorted by sequence, motif, strand and start. ``start``/``end``
            are the placement's window on the forward strand, as in
            [`scan`][moodspy.Scanner.scan].
        """
        if strand not in ("best", "both", "+", "-"):
            raise ValueError("strand must be 'best', 'both', '+' or '-'")
        if isinstance(seqs, str):
            seqs = [seqs]
        codes, offsets, run, _ = self._prepare(seqs, SPLIT_LENGTH, encoded=_encoded)
        n_m, n = self.n_motifs, codes.shape[0]
        n_chunks = 1 if self.n_jobs == 1 or n < 100_000 else self.n_jobs * 4
        edges = np.linspace(0, n, n_chunks + 1).astype(np.int64)
        if strand == "best":
            dense_score = np.empty((n_m, n), dtype=np.float64)
            dense_rev = np.empty((n_m, n), dtype=np.int8)
            args = (n_m, self._mat_flat, self._mat_off, self._mat_len, dense_score, dense_rev)
            if n_chunks == 1:
                _kernels.dense_scores_best(codes, run, 0, n, *args)
            else:
                with ThreadPoolExecutor(max_workers=self.n_jobs) as pool:
                    for f in [
                        pool.submit(_kernels.dense_scores_best, codes, run, edges[c], edges[c + 1], *args)
                        for c in range(n_chunks)
                    ]:
                        f.result()
            s_idx, motif, start, reverse, score = _kernels.collect_tracks_best(
                dense_score, dense_rev, offsets, n_m
            )
        else:
            strands = ["+", "-"] if strand == "both" else [strand]
            sel = np.array([k + (n_m if s == "-" else 0) for s in strands for k in range(n_m)], dtype=np.int64)
            dense = np.empty((sel.size, n), dtype=np.float64)
            args = (sel, self._mat_flat, self._mat_off, self._mat_len, dense)
            if n_chunks == 1:
                _kernels.dense_scores(codes, run, 0, n, *args)
            else:
                with ThreadPoolExecutor(max_workers=self.n_jobs) as pool:
                    for f in [
                        pool.submit(_kernels.dense_scores, codes, run, edges[c], edges[c + 1], *args)
                        for c in range(n_chunks)
                    ]:
                        f.result()
            row_rev = sel >= n_m
            s_idx, motif, start, reverse, score = _kernels.collect_tracks(
                dense, offsets, n_m, row_rev, False
            )
        out = pd.DataFrame(
            {
                "seq": s_idx,
                "motif": pd.Categorical.from_codes(motif, categories=self.labels),
                "start": start,
                "end": start + self._mat_len[:n_m][motif],
                "strand": pd.Categorical.from_codes(reverse, categories=["+", "-"]),
                "score": score,
            }
        )
        if pvalues:
            out["pvalue"] = self._pvalues(motif, score)
        return out

    def _pvalues(self, motif: np.ndarray, score: np.ndarray) -> np.ndarray:
        """P-value of each ``score`` under the null of forward matrix ``motif``."""
        if score.size == 0:
            return np.empty(0, dtype=np.float64)
        bg, prec = self.background, self.precision
        packed = self._flat_tails_cache
        if packed is None:
            for k in range(self.n_motifs):
                _check_dp_bounds(self._mats[k], prec)
            # Estimate total tail RAM; keep flat lookup when <= 256 MB, else stream per motif
            est_bytes = sum(
                int(np.sum(np.ceil((self._mats[k].max(axis=1) - self._mats[k].min(axis=1)) * prec) + 1)) * 8
                for k in range(self.n_motifs)
            )
            if est_bytes <= 256 * 2**20:
                if self.n_jobs == 1 or self.n_motifs < 2:
                    tails = [_upper_tail(self._mats[k], bg, prec) for k in range(self.n_motifs)]
                else:
                    with ThreadPoolExecutor(max_workers=self.n_jobs) as pool:
                        tails = list(pool.map(lambda k: _upper_tail(self._mats[k], bg, prec), range(self.n_motifs)))
                packed = _pack_tails(tails)
            else:
                pv = np.empty_like(score)
                order = np.argsort(motif, kind="stable")
                bounds = np.searchsorted(motif[order], np.arange(self.n_motifs + 1))

                def one(k):
                    tail, off = _upper_tail(self._mats[k], bg, prec)
                    idx = order[bounds[k] : bounds[k + 1]]
                    pv[idx] = _lookup_tail(tail, off, score[idx], prec)

                if self.n_jobs == 1 or self.n_motifs < 2:
                    for k in range(self.n_motifs):
                        one(k)
                else:
                    with ThreadPoolExecutor(max_workers=self.n_jobs) as pool:
                        for _ in pool.map(one, range(self.n_motifs)):
                            pass
                return pv

        tail_flat, tail_off, tail_len, score_off = packed
        return _lookup_pvalues_flat(motif, score, tail_flat, tail_off, tail_len, score_off, prec)


def _pack_tails(tails: list[tuple[np.ndarray, int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tail_len = np.array([t[0].shape[0] for t in tails], dtype=np.int64)
    tail_off = np.zeros(len(tails) + 1, dtype=np.int64)
    np.cumsum(tail_len, out=tail_off[1:])
    tail_flat = np.concatenate([t[0] for t in tails])
    score_off = np.array([t[1] for t in tails], dtype=np.int64)
    return tail_flat, tail_off, tail_len, score_off


def _check_encoded_array(arr: np.ndarray) -> None:
    if arr.ndim not in (1, 2):
        raise ValueError(f"encoded sequence array must be 1-D or 2-D, got shape {arr.shape}")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"encoded sequence array must have integer dtype, got {arr.dtype}")


def _encode_array(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert a 1-D ``(L,)`` or 2-D ``(n_seqs, L)`` integer array to ``(codes, offsets)``."""
    _check_encoded_array(arr)
    if arr.dtype == np.uint8:
        u8 = np.ascontiguousarray(arr)
    else:
        c = np.ascontiguousarray(arr)
        u8 = np.where((c >= 0) & (c < 4), c, 4).astype(np.uint8)
    if u8.ndim == 1:
        return u8, np.array([0, u8.shape[0]], dtype=np.int64)
    n_seqs, length = u8.shape
    return u8.ravel(), np.arange(n_seqs + 1, dtype=np.int64) * length


def _window_position(ed: np.ndarray, w: int) -> int:
    """Start of the length-``w`` window with the largest expected score gain."""
    current = float(ed[:w].sum())
    best, pos = current, 0
    for i in range(len(ed) - w):
        current -= ed[i]
        current += ed[i + w]
        if current > best:
            best, pos = current, i + 1
    return pos
