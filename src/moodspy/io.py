"""Motif file readers and writers.

Supported formats: JASPAR (``.jaspar``, bracketed or plain), raw JASPAR
PFM (``.pfm``, 4 rows of counts), MEME (minimal and full text output),
HOMER (``.motif``), HOCOMOCO (``.pcm``/``.pfm``/``.pwm``) and TRANSFAC.
"""

from __future__ import annotations

import gzip
import os
import re
from collections.abc import Iterable
from typing import Literal

import numpy as np

from .motifs import Motif, check_background

MotifFormat = Literal["jaspar", "pfm", "meme", "homer", "hocomoco", "transfac"]

_FLOAT = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def read_motifs(path: str | os.PathLike, format: MotifFormat | None = None) -> list[Motif]:
    """Read motifs from a file, detecting the format if not given."""
    fpath = os.fspath(path)
    opener = gzip.open if fpath.lower().endswith(".gz") else open
    with opener(fpath, "rt", encoding="utf-8") as fh:
        text = fh.read()
    fmt = format or _sniff(text, fpath)
    parsers = {
        "jaspar": parse_jaspar,
        "pfm": parse_pfm,
        "meme": parse_meme,
        "homer": parse_homer,
        "hocomoco": parse_hocomoco,
        "transfac": parse_transfac,
    }
    if fmt not in parsers:
        raise ValueError(f"unknown motif format {fmt!r} (expected one of {sorted(parsers)})")
    motifs = parsers[fmt](text)
    if fmt == "pfm" and motifs and not motifs[0].label:
        base = os.path.basename(fpath)
        if base.lower().endswith(".gz"):
            base = base[:-3]
        stem = os.path.splitext(base)[0]
        motifs[0].id = stem
    if not motifs:
        raise ValueError(f"no motifs found in {path} (format {fmt!r})")
    return motifs


def _sniff(text: str, path: str) -> MotifFormat:
    base = path[:-3] if path.lower().endswith(".gz") else path
    ext = os.path.splitext(base)[1].lower()
    head = text.lstrip()[:4000]
    if "MEME version" in head:
        return "meme"
    if re.search(r"^(P0|PO)(?:\s|$)", head, re.M) or (
        re.search(r"^ID(?:\s|$)", head, re.M) and re.search(r"^//\s*$", text, re.M)
    ):
        return "transfac"
    if head.startswith(">"):
        lines = [ln for ln in head.splitlines() if ln.strip()]
        hdr = lines[0]
        # Non-empty body lines belonging to the first motif record
        body: list[str] = []
        for ln in lines[1:]:
            if ln.startswith(">"):
                break
            if not ln.lstrip().startswith("#"):
                body.append(ln)
        if ext == ".jaspar" or any("[" in line or re.match(r"\s*[ACGTacgt]\s", line) for line in body[:4]):
            return "jaspar"
        rows = [[float(x) for x in _FLOAT.findall(ln)] for ln in body]
        rows = [r for r in rows if r]
        widths = [len(r) for r in rows]
        if widths and widths[0] != 4:
            # >ID name, then 4 rows of L values: JASPAR's "raw PFM" download
            return "jaspar"
        if ext in (".pcm", ".pwm"):
            return "hocomoco"
        if ext == ".motif":
            return "homer"
        # Disambiguate 4-column records: HOMER vs 4-bp raw JASPAR vs HOCOMOCO
        tab_parts = hdr.split("\t")
        has_homer_thr = False
        if len(tab_parts) >= 3:
            try:
                float(tab_parts[2])
                has_homer_thr = True
            except ValueError:
                pass
        if has_homer_thr:
            return "homer"
        if len(rows) == 4 and all(w == 4 for w in widths):
            arr = np.asarray(rows, dtype=np.float64)
            if (arr >= 0).all() and arr.max() > 1.0 and len(hdr.split()) >= 2:
                return "jaspar"
        if len(hdr.split()) == 1:
            return "hocomoco"
        if rows and any(v < 0 for r in rows for v in r):
            return "hocomoco"
        return "homer"
    return "pfm"


# ---------------------------------------------------------------------- JASPAR
def parse_jaspar(text: str) -> list[Motif]:
    """Parse JASPAR format: ``>ID name`` followed by A/C/G/T rows."""
    motifs = []
    # Only parse records that begin with '>' (skip any preamble)
    blocks = re.split(r"^>", text, flags=re.M)[1:] if re.search(r"^>", text, flags=re.M) else []
    for block in blocks:
        lines = [ln for ln in block.strip().splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        if len(lines) < 5:
            continue
        header = lines[0].split(None, 1)
        mid = header[0] if header else None
        name = header[1].strip() if len(header) > 1 else ""
        rows: dict[str, list[float]] = {}
        for ln in lines[1:5]:
            ln_clean = ln.split("#", 1)[0]
            m = re.match(r"^\s*([ACGTacgt])\s*(?:\[(.*?)\]|(.*?))\s*$", ln_clean)
            if m:
                body = m.group(2) if m.group(2) is not None else m.group(3)
                rows[m.group(1).upper()] = [float(x) for x in _FLOAT.findall(body)]
            else:
                rows["ACGT"[len(rows)]] = [float(x) for x in _FLOAT.findall(ln_clean)]
        if set(rows) != set("ACGT"):
            raise ValueError(f"JASPAR motif {mid!r} is missing rows {sorted(set('ACGT') - set(rows))}")
        motifs.append(Motif.from_counts([rows[b] for b in "ACGT"], name=name, id=mid))
    return motifs


def parse_pfm(text: str) -> list[Motif]:
    """Parse a raw PFM: 4 whitespace-separated rows (A, C, G, T)."""
    rows = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith(">"):
            raise ValueError("raw PFM cannot start with a '>' header; use parse_jaspar or read_motifs")
        vals = [float(x) for x in _FLOAT.findall(s.split("#", 1)[0])]
        if vals:
            rows.append(vals)
    if len(rows) != 4:
        raise ValueError(f"raw PFM must have 4 numeric rows, found {len(rows)}")
    if len({len(r) for r in rows}) != 1:
        raise ValueError(f"raw PFM rows have unequal lengths: {[len(r) for r in rows]}")
    return [Motif.from_counts(rows)]


def write_jaspar(motifs: Iterable[Motif], path: str | os.PathLike) -> None:
    """Write motifs in JASPAR format (probabilities are scaled to counts)."""
    with open(path, "w", encoding="utf-8") as fh:
        for i, m in enumerate(motifs):
            mat = _as_counts(m)
            mid = m.id or m.label or f"motif_{i}"
            fh.write(f">{mid}\t{m.name}\n" if m.name and m.name != mid else f">{mid}\n")
            for b, row in zip("ACGT", mat):
                fh.write(f"{b}  [ " + " ".join(_fmt(v) for v in row) + " ]\n")


# ---------------------------------------------------------------------- MEME
def parse_meme(text: str) -> list[Motif]:
    """Parse MEME text format (``MOTIF`` blocks with letter-probability matrices)."""
    alph_m = re.search(r'^ALPHABET(?:\s*=\s*([^#\n]+?)|\s+"([^"]+)")\s*(?:#.*)?$', text, re.M)
    if alph_m:
        raw_alph = (alph_m.group(1) or alph_m.group(2)).strip()
        letters = "".join(raw_alph.split()).upper()
        if letters not in ("ACGT", "DNA"):
            raise ValueError(f"only the ACGT alphabet is supported, file uses {raw_alph}")
    bg = None
    lines = text.splitlines()
    for idx_bg, ln_bg in enumerate(lines):
        if re.match(r"^\s*Background letter frequencies", ln_bg, re.I):
            pairs: list[tuple[str, str]] = []
            for ln_sub in lines[idx_bg + 1 :]:
                s_sub = ln_sub.strip()
                if not s_sub:
                    if pairs:
                        break
                    continue
                if re.match(r"^(?:MOTIF|ALPHABET|strands|letter-probability)", s_sub, re.I):
                    break
                found = re.findall(
                    r"\b([ACGTacgt])\s+([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)",
                    s_sub,
                )
                if not found:
                    break
                pairs.extend(found)
                if len(pairs) >= 4:
                    break
            if len(pairs) == 4:
                try:
                    bg = check_background({k.upper(): float(v) for k, v in pairs})
                except ValueError:
                    bg = None
            break
    motifs = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        if re.match(r"^MOTIF(?:\s|$)", ln):
            parts = ln.split(None, 2)
            mid = parts[1] if len(parts) > 1 else f"motif_{len(motifs)}"
            name = parts[2].strip() if len(parts) > 2 else ""
            j = i + 1
            while j < len(lines) and not lines[j].lstrip().startswith("letter-probability"):
                if re.match(r"^MOTIF(?:\s|$)", lines[j]):
                    break
                j += 1
            if j >= len(lines) or re.match(r"^MOTIF(?:\s|$)", lines[j]):
                i = j
                continue
            header = lines[j]
            alength = re.search(r"\balength\s*=\s*(\d+)", header)
            if alength and int(alength.group(1)) != 4:
                raise ValueError(f"MEME motif {mid!r}: only alength=4 is supported, got {alength.group(1)}")
            width = re.search(r"\bw\s*=\s*(\d+)", header)
            nsites = re.search(r"\bnsites\s*=\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)", header)
            rows = []
            j += 1
            while j < len(lines) and (width is None or len(rows) < int(width.group(1))):
                if re.match(r"^(?:MOTIF|URL)(?:\s|$)", lines[j]):
                    break
                vals = _FLOAT.findall(lines[j])
                if len(vals) == 4:
                    rows.append([float(v) for v in vals])
                elif rows:
                    break
                j += 1
            if not rows:
                raise ValueError(f"MEME motif {mid!r} has no probability rows")
            motifs.append(
                Motif.from_probabilities(
                    np.array(rows).T, name=name, id=mid,
                    nsites=float(nsites.group(1)) if nsites else None,
                    background=bg,
                )
            )
            i = j
        else:
            i += 1
    return motifs


def write_meme(motifs: Iterable[Motif], path: str | os.PathLike, background=None) -> None:
    """Write motifs in minimal MEME format."""
    bg = np.full(4, 0.25) if background is None else check_background(background)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("MEME version 4\n\nALPHABET= ACGT\n\nstrands: + -\n\n")
        fh.write("Background letter frequencies\n")
        fh.write(" ".join(f"{b} {v:.4f}" for b, v in zip("ACGT", bg)) + "\n\n")
        for i, m in enumerate(motifs):
            probs = m.probabilities(pseudocount=0.0) if m.kind != "log-odds" else m.probabilities()
            mid = m.id or m.label or f"motif_{i}"
            name = f" {m.name}" if m.name and m.name != mid else ""
            nsites = (
                m.nsites
                if (m.nsites is not None and m.nsites > 0)
                else (m.matrix.sum(axis=0).max() if m.kind == "counts" else 20)
            )
            fh.write(f"MOTIF {mid}{name}\n")
            fh.write(f"letter-probability matrix: alength= 4 w= {m.length} nsites= {_fmt(nsites)} E= 0\n")
            for col in probs.T:
                fh.write(" ".join(f"{v:.6f}" for v in col) + "\n")
            fh.write("\n")


# ---------------------------------------------------------------------- HOMER
def parse_homer(text: str) -> list[Motif]:
    """Parse HOMER ``.motif`` files (``>consensus  name  log-odds-threshold ...``)."""
    motifs = []
    blocks = re.split(r"^>", text, flags=re.M)[1:] if re.search(r"^>", text, flags=re.M) else []
    for block in blocks:
        lines = [ln for ln in block.strip().splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        if len(lines) < 2:
            continue
        meta = {}
        if "\t" in lines[0]:
            header = lines[0].split("\t")
            name = header[1].strip() if len(header) > 1 else header[0].strip()
            if len(header) > 2:
                try:
                    meta["homer_threshold"] = float(header[2])
                except ValueError:
                    pass
        else:
            tokens = lines[0].split()
            if len(tokens) >= 3:
                try:
                    meta["homer_threshold"] = float(tokens[-1])
                    name = " ".join(tokens[1:-1])
                except ValueError:
                    name = " ".join(tokens[1:])
            elif len(tokens) == 2:
                name = tokens[1]
            else:
                name = tokens[0]
        rows = [[float(x) for x in _FLOAT.findall(ln)] for ln in lines[1:]]
        if any(len(r) != 4 for r in rows):
            raise ValueError(f"HOMER motif {name!r}: every row must hold 4 values (A, C, G, T)")
        motifs.append(Motif.from_probabilities(np.array(rows).T, name=name, id=None, meta=meta))
    return motifs


# ---------------------------------------------------------------------- HOCOMOCO
def parse_hocomoco(text: str) -> list[Motif]:
    """Parse HOCOMOCO ``.pcm``, ``.pfm`` and ``.pwm`` files.

    Each record is a ``>ID`` line followed by one row of A, C, G, T values
    per position. The kind (counts, probability or log-odds) is inferred from
    the values; log-odds are taken as natural-log scores against a uniform
    background, which is how HOCOMOCO computes its PWMs.
    """
    motifs = []
    blocks = re.split(r"^>", text, flags=re.M)[1:] if re.search(r"^>", text, flags=re.M) else []
    for block in blocks:
        lines = [ln for ln in block.strip().splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        if len(lines) < 2:
            continue
        header = lines[0].split(None, 1)
        mid = header[0] if header else None
        name = header[1].strip() if len(header) > 1 else ""
        rows = [[float(x) for x in _FLOAT.findall(ln)] for ln in lines[1:]]
        if any(len(r) != 4 for r in rows):
            raise ValueError(f"HOCOMOCO motif {mid!r}: every row must hold 4 values (A, C, G, T)")
        mat = np.array(rows).T
        motifs.append(Motif(mat, name=name, id=mid, log_base=np.e))
    return motifs


# ---------------------------------------------------------------------- TRANSFAC
def parse_transfac(text: str) -> list[Motif]:
    """Parse TRANSFAC matrices (``ID``/``NA`` + ``P0`` table, ``//`` separated)."""
    motifs = []

    def _flush(rows, cols, name, mid):
        if not rows:
            return
        mat = np.array(rows).T
        if cols and [c.upper() for c in cols] != list("ACGT"):
            upper = [c.upper() for c in cols]
            if set(upper) != set("ACGT"):
                raise ValueError(f"TRANSFAC motif {mid!r}: expected A/C/G/T columns, got {cols}")
            mat = mat[[upper.index(b) for b in "ACGT"]]
        motifs.append(Motif(mat, name=name or "", id=mid))

    for record in re.split(r"^//\s*$", text, flags=re.M):
        mid = name = None
        rows: list[list[float]] = []
        cols: list[str] | None = None
        in_matrix = False
        for ln in record.splitlines():
            tag_m = re.match(r"^(AC|ID|NA|P0|PO)(?:\s+(.*)|\s*)$", ln)
            if tag_m:
                key = tag_m.group(1)
                rest = (tag_m.group(2) or "").strip()
                if key in ("AC", "ID"):
                    if rows:
                        _flush(rows, cols, name, mid)
                        mid = name = None
                        rows, cols, in_matrix = [], None, False
                    if mid is None and rest:
                        mid = rest
                elif key == "NA":
                    if rows:
                        _flush(rows, cols, name, mid)
                        mid = name = None
                        rows, cols, in_matrix = [], None, False
                    name = rest
                elif key in ("P0", "PO"):
                    if rows:
                        _flush(rows, cols, name, mid)
                        rows = []
                    cols = rest.split()[:4]
                    in_matrix = True
            elif in_matrix and re.match(r"^\d+\s", ln):
                vals = ln.split()[1:5]
                if len(vals) != 4:
                    raise ValueError(f"TRANSFAC motif {mid!r}: expected 4 values per position row")
                rows.append([float(v) for v in vals])
            elif in_matrix and ln.strip() and not re.match(r"^\d+\s", ln):
                in_matrix = False
        _flush(rows, cols, name, mid)
    return motifs


# ---------------------------------------------------------------------- helpers
def _as_counts(m: Motif) -> np.ndarray:
    if m.kind == "counts":
        return m.matrix
    probs = m.matrix if m.kind == "probability" else m.probabilities()
    return probs * (m.nsites or 100.0)


def _fmt(v: float) -> str:
    return str(int(round(v))) if abs(v - round(v)) < 1e-9 else f"{v:.4g}"
