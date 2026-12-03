"""Read the dataset's immutable fitted and held-out exchange lists."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from steelgraph.config import AssetError


@dataclass(frozen=True)
class FoldSplit:
    role: str
    fit: tuple[str, ...]
    held: tuple[str, ...]


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def principal_folds(dataset: Path) -> dict[int, FoldSplit]:
    """Return the three principal purged group CV folds after leakage checks."""
    manifest = load_json(dataset / "splits.json")
    reviewed = manifest.get("schema_version") == 2
    fits = manifest.get("fits", {})
    roles = manifest["roles" if reviewed else "evaluation_roles"]
    samples = load_json(dataset / "annotations.json")["samples"]
    pairs = [tuple(row) for row in manifest.get("guard_pairs", ())]
    result: dict[int, FoldSplit] = {}
    seen: set[str] = set()
    for number in (1, 2, 3):
        prefix = "cv_all" if reviewed else "p3_extended"
        role = f"{prefix}_{number:02d}"
        split = roles[role]
        expected = "purged_group_cv" if reviewed else "P3/P5"
        fit = tuple(split["train"] if reviewed else fits[split["fit_id"]]["fit"])
        held = tuple(split["held"])
        training, validation = set(fit), set(held)
        if (
            split["protocol"] != expected
            or len(training) != len(fit)
            or len(validation) != len(held)
            or training & validation
            or validation & seen
            or (training | validation) - samples.keys()
        ):
            raise AssetError(f"Inconsistent fit or held-out list for {role}.")
        if any(
            (a in training and b in validation)
            or (b in training and a in validation)
            for a, b in pairs
        ):
            raise AssetError(f"Protective split constraint violated in {role}.")
        seen.update(held)
        result[number] = FoldSplit(role, fit, held)
    if reviewed and seen != samples.keys():
        raise AssetError("Reviewed principal folds must cover the full corpus.")
    return result
