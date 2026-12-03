"""Load the immutable asset inventory used by the SteelGraph client."""

import json
import os
import re
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

MODEL_NAMES = {"convnext": "ConvNeXt-Tiny", "resnet18": "ResNet-18"}
EVALUATION_BATCH_SIZE = 3


def default_workers() -> int:
    """Use half of the logical CPUs available to the current process."""
    available = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count() or 1
    )
    return max(1, available // 2)


class AssetError(ValueError):
    """The requested asset is missing or fails a release integrity check."""


def component(value: str) -> str:
    """Validate a manifest value intended to be one filesystem component."""
    if not isinstance(value, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._-]*", value
    ):
        raise AssetError("Invalid asset name in the release manifest.")
    return value


def sha256_value(value: str | None, label: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise AssetError(
            f"SHA-256 for {label} is pending in the release manifest."
        )
    return value


@dataclass(frozen=True)
class Archive:
    name: str
    filename: str
    sha256: str | None
    tree_sha256: str | None
    bytes: int | None
    extracted_bytes: int | None


@dataclass(frozen=True)
class Fold:
    filename: str
    sha256: str | None
    bytes: int | None


@dataclass(frozen=True)
class Model:
    folder: str
    repository: str | None
    revision: str | None
    folds: dict[int, Fold]


@dataclass(frozen=True)
class Release:
    version: str
    dataset_version: str
    github_url: str | None
    article_doi: str | None
    zenodo_record: str | None
    zenodo_doi: str | None
    zenodo_folder: str
    archives: dict[str, Archive]
    models: dict[str, Model]


def _manifest_dict(path: Path | None) -> dict[str, Any]:
    source = (
        path
        if path
        else files("steelgraph").joinpath("configs", "release.json")
    )
    with source.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_release(path: Path | None = None) -> Release:
    """Load the packaged manifest, or a separately supplied release manifest."""
    body = _manifest_dict(path)
    try:
        if body["schema_version"] != 1:
            raise AssetError("Unsupported release manifest schema.")
        zenodo = body["zenodo"]
        return Release(
            version=component(body["version"]),
            dataset_version=component(
                body.get("dataset_version", body["version"])
            ),
            github_url=body["github_url"],
            article_doi=body["article_doi"],
            zenodo_record=zenodo["record"],
            zenodo_doi=zenodo["doi"],
            zenodo_folder=component(zenodo["folder"]),
            archives={
                name: Archive(component(name), **row)
                for name, row in zenodo["archives"].items()
            },
            models={
                key: Model(
                    folder=component(row["folder"]),
                    repository=row["repository"],
                    revision=row["revision"],
                    folds={int(k): Fold(**v) for k, v in row["folds"].items()},
                )
                for key, row in body["models"].items()
            },
        )
    except (KeyError, TypeError) as error:
        raise AssetError("Invalid release manifest fields.") from error
