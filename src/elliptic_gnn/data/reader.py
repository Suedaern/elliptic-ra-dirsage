"""Raw CSV readers for the Elliptic release (no cleaning, no row removal, no type coercion of IDs).

Transaction IDs are read as strings, checked to be plain non-negative decimal integers and only then converted
to ``int64``, so floating-point parsing can never alter an identifier. Feature values are parsed as float64.
Problems are reported, never silently repaired.
"""

from __future__ import annotations

import codecs
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from elliptic_gnn.errors import EllipticGNNError

__all__ = [
    "CLASSES_FILE",
    "EDGES_FILE",
    "FEATURES_FILE",
    "FileFormat",
    "RawDataError",
    "RawDataset",
    "parse_id_column",
    "read_classes",
    "read_dataset",
    "read_edges",
    "read_features",
    "sniff_format",
]

FEATURES_FILE = "elliptic_txs_features.csv"
CLASSES_FILE = "elliptic_txs_classes.csv"
EDGES_FILE = "elliptic_txs_edgelist.csv"
_ID_PATTERN = r"^[0-9]{1,18}$"


class RawDataError(EllipticGNNError):
    """A raw file cannot be parsed according to the expected format."""


@dataclass(frozen=True)
class FileFormat:
    encoding: str
    delimiter: str
    has_header: bool
    first_fields: tuple[str, ...]
    bom: bool


@dataclass
class RawDataset:
    features: pd.DataFrame  # columns: c0 (txId, int64), c1 (time step, int64), c2..cN (float64)
    classes: pd.DataFrame  # columns: txId (int64), class (str)
    edges: pd.DataFrame  # columns: src (int64), dst (int64)
    formats: dict[str, FileFormat] = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)


def sniff_format(path: Path, sample_bytes: int = 1 << 16) -> FileFormat:
    raw = Path(path).read_bytes()[:sample_bytes]
    if not raw:
        raise RawDataError(f"{Path(path).name}: file is empty")
    bom = raw.startswith(codecs.BOM_UTF8)
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise RawDataError(f"{Path(path).name}: not valid UTF-8") from exc
    encoding = "ascii" if raw.isascii() else "utf-8"
    first = text.splitlines()[0]
    counts = {d: first.count(d) for d in (",", ";", "\t", "|")}
    delimiter = max(counts, key=lambda d: counts[d])
    if counts[delimiter] == 0:
        raise RawDataError(f"{Path(path).name}: no delimiter found in the first line")
    fields = tuple(first.split(delimiter))
    has_header = not fields[0].strip().isdigit()
    return FileFormat(encoding, delimiter, has_header, fields[:3], bom)


def parse_id_column(values: pd.Series, name: str) -> tuple[np.ndarray, list[str]]:
    """Convert a string column of decimal IDs to int64 without any float round-trip."""
    issues: list[str] = []
    s = values.astype("string")
    missing = int(s.isna().sum())
    if missing:
        issues.append(f"{name}: {missing} missing identifiers")
    ok = s.str.fullmatch(_ID_PATTERN).fillna(False).to_numpy(dtype=bool)
    bad = int((~ok).sum()) - missing
    if bad:
        issues.append(f"{name}: {bad} identifiers are not plain decimal integers")
    out = np.full(len(s), -1, dtype=np.int64)
    out[ok] = s[ok].astype("int64").to_numpy()
    return out, issues


def read_features(path: Path) -> tuple[pd.DataFrame, FileFormat, list[str]]:
    fmt = sniff_format(path)
    if fmt.has_header:
        raise RawDataError(f"{Path(path).name}: a header row was found; the release has none")
    try:
        df = pd.read_csv(
            path,
            header=None,
            sep=fmt.delimiter,
            dtype={0: "string", 1: "string"},
            engine="c",
            on_bad_lines="error",
            skip_blank_lines=False,
        )
    except (pd.errors.ParserError, ValueError) as exc:
        raise RawDataError(f"{Path(path).name}: malformed CSV: {exc}") from exc
    df.columns = [f"c{i}" for i in range(df.shape[1])]
    issues: list[str] = []
    if df.shape[1] < 3:
        raise RawDataError(f"{Path(path).name}: expected at least 3 columns, found {df.shape[1]}")
    ids, id_issues = parse_id_column(df["c0"], "features.txId")
    steps, step_issues = parse_id_column(df["c1"], "features.time_step")
    issues += id_issues + step_issues
    df["c0"] = ids
    df["c1"] = steps
    for col in df.columns[2:]:
        if df[col].dtype.kind not in "fi":
            issues.append(f"features.{col}: non-numeric values")
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df, fmt, issues


def read_classes(path: Path) -> tuple[pd.DataFrame, FileFormat, list[str]]:
    fmt = sniff_format(path)
    try:
        df = pd.read_csv(
            path,
            sep=fmt.delimiter,
            dtype="string",
            engine="c",
            on_bad_lines="error",
            keep_default_na=False,
            header=0 if fmt.has_header else None,
        )
    except (pd.errors.ParserError, ValueError) as exc:
        raise RawDataError(f"{Path(path).name}: malformed CSV: {exc}") from exc
    if df.shape[1] != 2:
        raise RawDataError(f"{Path(path).name}: expected 2 columns, found {df.shape[1]}")
    df.columns = ["txId", "class"]
    ids, issues = parse_id_column(df["txId"].replace("", pd.NA), "classes.txId")
    df["txId"] = ids
    df["class"] = df["class"].astype(str).str.strip()
    return df, fmt, issues


def read_edges(path: Path) -> tuple[pd.DataFrame, FileFormat, list[str]]:
    fmt = sniff_format(path)
    try:
        df = pd.read_csv(
            path,
            sep=fmt.delimiter,
            dtype="string",
            engine="c",
            on_bad_lines="error",
            header=0 if fmt.has_header else None,
        )
    except (pd.errors.ParserError, ValueError) as exc:
        raise RawDataError(f"{Path(path).name}: malformed CSV: {exc}") from exc
    if df.shape[1] != 2:
        raise RawDataError(f"{Path(path).name}: expected 2 columns, found {df.shape[1]}")
    df.columns = ["src", "dst"]
    src, i1 = parse_id_column(df["src"], "edges.src")
    dst, i2 = parse_id_column(df["dst"], "edges.dst")
    return pd.DataFrame({"src": src, "dst": dst}), fmt, i1 + i2


def read_dataset(raw_dir: Path) -> RawDataset:
    raw_dir = Path(raw_dir)
    for name in (FEATURES_FILE, CLASSES_FILE, EDGES_FILE):
        if not (raw_dir / name).is_file():
            raise RawDataError(f"missing dataset file: {name}")
    features, ff, fi = read_features(raw_dir / FEATURES_FILE)
    classes, cf, ci = read_classes(raw_dir / CLASSES_FILE)
    edges, ef, ei = read_edges(raw_dir / EDGES_FILE)
    return RawDataset(
        features, classes, edges, {FEATURES_FILE: ff, CLASSES_FILE: cf, EDGES_FILE: ef}, fi + ci + ei
    )


def read_features_until(path: Path, max_step: int, chunksize: int = 20_000) -> tuple[pd.DataFrame, int]:
    """Read only rows with time step <= ``max_step``; later rows are discarded chunk by chunk at parse time.

    Returns the retained rows (same column layout as :func:`read_features`) and the number of discarded rows.
    Discarded rows are never stored or returned.
    """
    fmt = sniff_format(path)
    if fmt.has_header:
        raise RawDataError(f"{Path(path).name}: a header row was found; the release has none")
    kept: list[pd.DataFrame] = []
    discarded = 0
    try:
        reader = pd.read_csv(
            path,
            header=None,
            sep=fmt.delimiter,
            dtype={0: "string", 1: "string"},
            engine="c",
            on_bad_lines="error",
            chunksize=chunksize,
        )
        for chunk in reader:
            chunk.columns = [f"c{i}" for i in range(chunk.shape[1])]
            steps, issues = parse_id_column(chunk["c1"], "features.time_step")
            if issues:
                raise RawDataError("; ".join(issues))
            keep = steps <= max_step
            discarded += int((~keep).sum())
            part = chunk.loc[keep].copy()
            ids, id_issues = parse_id_column(part["c0"], "features.txId")
            if id_issues:
                raise RawDataError("; ".join(id_issues))
            part["c0"] = ids
            part["c1"] = steps[keep]
            kept.append(part)
            del chunk
    except (pd.errors.ParserError, ValueError) as exc:
        raise RawDataError(f"{Path(path).name}: malformed CSV: {exc}") from exc
    df = pd.concat(kept, ignore_index=True) if kept else pd.DataFrame()
    return df, discarded
