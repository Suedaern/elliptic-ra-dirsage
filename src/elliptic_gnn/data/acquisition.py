"""Download from the official Kaggle endpoint and extract safely into ``data/raw/elliptic/``.

* The licence gate must pass first.
* Only the official endpoint ``https://www.kaggle.com/api/v1/datasets/download/<owner>/<dataset>`` is used.
  Kaggle answers with a redirect to its own storage bucket; the signed redirect URL is never logged.
* No credentials are used or stored. If the endpoint demands authentication, the download stops with
  instructions for a manual download.
* Existing files are never overwritten. Extraction rejects absolute paths, traversal, links, unexpected
  members and oversized members, and verifies each member's CRC (``zipfile``).
"""

from __future__ import annotations

import hashlib
import shutil
import stat
import urllib.error
import urllib.request
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from elliptic_gnn.errors import ArtifactExistsError, EllipticGNNError
from elliptic_gnn.infrastructure.paths import resolve_within, validate_relative_path

__all__ = [
    "EXPECTED_MEMBERS",
    "OFFICIAL_DOWNLOAD_URL",
    "AcquisitionError",
    "ExtractedFile",
    "download_archive",
    "extract_archive",
]

OFFICIAL_DOWNLOAD_URL = "https://www.kaggle.com/api/v1/datasets/download/ellipticco/elliptic-data-set"
ALLOWED_REDIRECT_PREFIXES = (
    "https://storage.googleapis.com/kaggle-data-sets/",
    "https://storage.googleapis.com:443/kaggle-data-sets/",
)
EXPECTED_MEMBERS = (
    "elliptic_bitcoin_dataset/elliptic_txs_classes.csv",
    "elliptic_bitcoin_dataset/elliptic_txs_edgelist.csv",
    "elliptic_bitcoin_dataset/elliptic_txs_features.csv",
)
MAX_MEMBER_BYTES = 2 * 1024**3


class AcquisitionError(EllipticGNNError):
    """Download or extraction failed or was refused."""


@dataclass(frozen=True)
class ExtractedFile:
    member: str
    path: Path
    size_bytes: int
    sha256: str


class _RedirectGuard(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        if not newurl.startswith(ALLOWED_REDIRECT_PREFIXES):
            raise AcquisitionError("redirect to a non-Kaggle host refused")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


Opener = Callable[[str], IO[bytes]]


def _default_opener(url: str) -> IO[bytes]:
    opener = urllib.request.build_opener(_RedirectGuard())
    request = urllib.request.Request(url, headers={"User-Agent": "elliptic-gnn-research-client"})  # noqa: S310
    return opener.open(request, timeout=120)  # type: ignore[no-any-return]


def download_archive(target: Path, *, url: str = OFFICIAL_DOWNLOAD_URL, opener: Opener | None = None) -> str:
    """Stream the archive to ``target`` (no overwrite). Returns its SHA-256."""
    if url != OFFICIAL_DOWNLOAD_URL:
        raise AcquisitionError("only the official Kaggle download endpoint is allowed")
    target = Path(target)
    if target.exists():
        raise ArtifactExistsError(f"archive already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    if partial.exists():
        partial.unlink()
    digest = hashlib.sha256()
    try:
        with (opener or _default_opener)(url) as response, partial.open("xb") as out:
            while chunk := response.read(1 << 20):
                digest.update(chunk)
                out.write(chunk)
    except urllib.error.HTTPError as exc:
        partial.unlink(missing_ok=True)
        if exc.code in (401, 403):
            raise AcquisitionError(
                "the official endpoint requires authentication: download the archive manually from "
                "https://www.kaggle.com/datasets/ellipticco/elliptic-data-set "
                "(see docs/DATASET_ACQUISITION.md)"
            ) from exc
        raise AcquisitionError(f"download failed with HTTP {exc.code}") from exc
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    partial.rename(target)
    return digest.hexdigest()


def extract_archive(
    archive: Path, dest: Path, *, expected: tuple[str, ...] = EXPECTED_MEMBERS
) -> list[ExtractedFile]:
    """Validate every member, then extract the expected files into ``dest`` without overwriting."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    try:
        zf = zipfile.ZipFile(archive)
    except zipfile.BadZipFile as exc:
        raise AcquisitionError(f"not a valid zip archive: {archive}") from exc
    with zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        names = sorted(i.filename for i in infos)
        if names != sorted(expected):
            raise AcquisitionError(f"unexpected archive members: {names}")
        for info in infos:
            validate_relative_path(info.filename)
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise AcquisitionError(f"symbolic link in archive: {info.filename}")
            if info.file_size > MAX_MEMBER_BYTES:
                raise AcquisitionError(f"member too large: {info.filename}")
        try:
            bad = zf.testzip()
        except (zipfile.BadZipFile, zlib.error, OSError) as exc:
            raise AcquisitionError(f"archive member is corrupt: {exc}") from exc
        if bad is not None:
            raise AcquisitionError(f"CRC check failed for {bad}")
        results: list[ExtractedFile] = []
        for info in sorted(infos, key=lambda i: i.filename):
            name = Path(info.filename).name
            target = resolve_within(dest, name)
            if target.exists():
                raise ArtifactExistsError(f"refusing to overwrite {target}")
            digest = hashlib.sha256()
            tmp = target.with_name(target.name + ".part")
            tmp.unlink(missing_ok=True)
            with zf.open(info) as src, tmp.open("xb") as out:
                while chunk := src.read(1 << 20):
                    digest.update(chunk)
                    out.write(chunk)
            if tmp.stat().st_size != info.file_size:
                tmp.unlink()
                raise AcquisitionError(f"size mismatch after extracting {info.filename}")
            try:
                tmp.rename(target)  # fails if the target exists (Windows); checked above for POSIX
            except FileExistsError as exc:  # pragma: no cover - race with the exists() check above
                tmp.unlink(missing_ok=True)
                raise ArtifactExistsError(f"refusing to overwrite {target}") from exc
            results.append(ExtractedFile(info.filename, target, info.file_size, digest.hexdigest()))
    return results


def copy_manual_archive(source: Path, target: Path) -> None:
    """Copy a manually downloaded archive into place (no overwrite)."""
    if Path(target).exists():
        raise ArtifactExistsError(f"archive already exists: {target}")
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
