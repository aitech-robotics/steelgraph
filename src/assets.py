"""Obtain and verify release assets without executing archive contents."""

import hashlib
import os
import re
import shutil
import stat
import sys
import tempfile
from pathlib import Path
from typing import BinaryIO
from urllib.request import Request, urlopen
from zipfile import ZipFile, ZipInfo

from steelgraph.config import (
    Archive,
    AssetError,
    Release,
    component,
    sha256_value,
)

BUFFER = 2**20


def default_assets() -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return Path(os.environ.get("STEELGRAPH_ASSETS", base / "steelgraph"))


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _positive_size(size: int | None, label: str) -> int:
    if type(size) is not int or size <= 0:
        raise AssetError(f"Byte length of {label} is pending in the manifest.")
    return size


def verify_file(path: Path, digest: str, size: int) -> None:
    if path.is_symlink() or not path.is_file():
        raise AssetError(f"Asset not found as a regular file: {path.name}")
    if path.stat().st_size != size or sha256_file(path) != digest:
        raise AssetError(f"Size or SHA-256 mismatch: {path.name}")


def tree_digest(root: Path) -> str:
    """Hash sorted relative filenames and their file digests."""
    if root.is_symlink() or not root.is_dir():
        raise AssetError(f"Expected an asset directory: {root.name}")
    files = []
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise AssetError("The asset cache contains a non-regular entry.")
        if path.is_file():
            files.append(path.relative_to(root).as_posix())
    index = hashlib.sha256()
    for name in sorted(files):
        index.update(f"{sha256_file(root / name)}  {name}\n".encode())
    return index.hexdigest()


def _member_path(info: ZipInfo, prefix: str) -> tuple[str, ...]:
    name = info.orig_filename
    parts = name.removesuffix("/").split("/")
    if (
        parts[0] != prefix
        or (len(parts) < 2 and not info.is_dir())
        or any(
            part in {"", ".", ".."} or re.search(r"[\\:\x00-\x1f\x7f]", part)
            for part in parts
        )
    ):
        raise AssetError(f"Unexpected or unsafe ZIP member in {prefix}.zip.")
    mode = stat.S_IFMT(info.external_attr >> 16)
    if mode not in (0, stat.S_IFDIR if info.is_dir() else stat.S_IFREG):
        raise AssetError(f"Non-regular ZIP member in {prefix}.zip.")
    return tuple(parts)


def unpack(
    archive: Path,
    scratch: Path,
    prefix: str,
    extracted_bytes: int,
) -> Path:
    """Extract regular files into a caller-owned empty staging directory."""
    with ZipFile(archive) as source:
        entries: dict[tuple[str, ...], ZipInfo] = {}
        payload_size = 0
        for info in source.infolist():
            parts = _member_path(info, prefix)
            if parts in entries:
                raise AssetError(f"Duplicate ZIP entry in {archive.name}.")
            entries[parts] = info
            payload_size += info.file_size
        if (
            not entries
            or len(entries) > 100_000
            or payload_size != extracted_bytes
        ):
            raise AssetError(
                f"Unexpected expanded size or file count: {archive.name}"
            )

        for relative, info in entries.items():
            dest = scratch.joinpath(*relative)
            if info.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                with source.open(info) as reader, dest.open("xb") as writer:
                    shutil.copyfileobj(reader, writer, length=BUFFER)
    return scratch / prefix


def _download_stream(
    reader: BinaryIO, writer: BinaryIO, *, size: int, filename: str
) -> None:
    read_bytes, next_report = 0, 0
    while block := reader.read(BUFFER):
        read_bytes += len(block)
        if read_bytes > size:
            raise AssetError(f"{filename} exceeds its pinned byte length.")
        writer.write(block)
        progress = (100 * read_bytes) // size
        if progress >= next_report:
            print(f"{filename}: {progress}%", file=sys.stderr)
            next_report = (progress // 10 + 1) * 10
    if read_bytes != size:
        raise AssetError(f"Incomplete download of {filename}.")


def _download_zenodo(
    record: str | None, filename: str, size: int, path: Path
) -> None:
    if not isinstance(record, str) or not re.fullmatch(r"[0-9]+", record):
        raise AssetError(
            "Zenodo record is pending. Use --local-release to stage assets."
        )
    url = f"https://zenodo.org/records/{record}/files/{filename}?download=1"
    request = Request(url, headers={"User-Agent": "SteelGraph"})
    if token := os.environ.get("ZENODO_ACCESS_TOKEN"):
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    with urlopen(request, timeout=120) as response, path.open("xb") as output:
        _download_stream(response, output, size=size, filename=filename)


class Assets:
    """Resolve and verify data and weights from the pinned release."""

    def __init__(
        self,
        release: Release,
        root: Path,
        *,
        local_release: Path | None = None,
        offline: bool = False,
    ) -> None:
        self.release = release
        self.root = root / release.version
        self.local_release = local_release
        self.offline = offline

    def _local_archive(self, spec: Archive) -> Path | None:
        if self.local_release is None:
            return None
        if (self.local_release / "01_Zenodo").is_dir():
            return self.local_release / "01_Zenodo" / component(spec.filename)
        return (
            self.local_release
            / "zenodo"
            / self.release.zenodo_folder
            / component(spec.filename)
        )

    def archive(self, name: str) -> Path:
        spec = self.release.archives[name]
        filename = component(spec.filename)
        contents = sha256_value(spec.tree_sha256, f"expanded {filename}")
        destination = self.root / component(spec.name)
        if destination.exists() or destination.is_symlink():
            if tree_digest(destination) != contents:
                raise AssetError(
                    f"Corrupt cache ({destination.name}). "
                    "Choose another --assets directory or remove the corrupt copy."
                )
            return destination

        local = self._local_archive(spec)
        if local is None and self.offline:
            raise AssetError(f"{filename} is unavailable in the offline cache.")
        expected = sha256_value(spec.sha256, filename)
        size = _positive_size(spec.bytes, filename)
        extracted_size = _positive_size(spec.extracted_bytes, filename)

        self.root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.root) as temporary:
            stage = Path(temporary)
            if local is None:
                local = stage / filename
                _download_zenodo(
                    self.release.zenodo_record, filename, size, local
                )
            verify_file(local, expected, size)
            extracted = unpack(local, stage, spec.name, extracted_size)
            if tree_digest(extracted) != contents:
                raise AssetError(
                    f"Expanded directory SHA-256 mismatch: {filename}"
                )
            try:
                extracted.rename(destination)
            except OSError:
                if (
                    not destination.is_dir()
                    or tree_digest(destination) != contents
                ):
                    raise
        return destination

    def checkpoint(self, model: str, fold: int) -> Path:
        spec = self.release.models[model]
        if fold not in spec.folds:
            raise AssetError(f"No pinned checkpoint for {model}, role {fold}.")
        file = spec.folds[fold]
        parts = file.filename.split("/")
        if not parts or any(component(part) != part for part in parts):
            raise AssetError("Invalid checkpoint path.")
        name = Path(*parts)
        if name.suffix != ".safetensors":
            raise AssetError("Only safetensors checkpoints are supported.")
        expected = sha256_value(file.sha256, f"{model} {name}")
        size = _positive_size(file.bytes, name.as_posix())
        dest = self.root / "models" / component(spec.folder) / name
        if dest.exists() or dest.is_symlink():
            verify_file(dest, expected, size)
            return dest

        if self.local_release is not None:
            layout = "02_HuggingFace"
            if not (self.local_release / layout).is_dir():
                layout = "huggingface"
            source = self.local_release / layout / component(spec.folder) / name
        else:
            if self.offline:
                raise AssetError(
                    f"{model} {name} is unavailable in the offline cache."
                )
            source = self._hub_checkpoint(model, name.as_posix())

        verify_file(source, expected, size)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
            copy = Path(temp) / name.name
            shutil.copyfile(source, copy)
            verify_file(copy, expected, size)
            copy.replace(dest)
        return dest

    def _hub_checkpoint(self, model: str, filename: str) -> Path:
        from huggingface_hub import hf_hub_download

        spec = self.release.models[model]
        if (
            not spec.repository
            or not re.fullmatch(r"[\w.-]+/[\w.-]+", spec.repository)
            or not spec.revision
            or not re.fullmatch(r"[a-f0-9]{40}", spec.revision)
        ):
            raise AssetError(
                f"Hugging Face repository and commit for {model} are pending. "
                "Use --local-release to stage the checkpoints."
            )
        print(
            f"Fetching {model} {filename} at its pinned revision.",
            file=sys.stderr,
        )
        path = hf_hub_download(
            repo_id=spec.repository,
            filename=filename,
            revision=spec.revision,
            endpoint="https://huggingface.co",
        )
        return Path(path).resolve()
