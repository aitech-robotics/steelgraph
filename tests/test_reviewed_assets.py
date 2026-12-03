"""Revised release paths may be nested and are pinned by content."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from steelgraph.assets import Assets
from steelgraph.cli import main
from steelgraph.config import AssetError, Fold, _manifest_dict, load_release


def test_pending_reviewed_model_pins_fail(tmp_path, capsys):
    draft = _manifest_dict(None)
    for model in draft["models"].values():
        model["folds"] = {}
    manifest = tmp_path / "draft.json"
    manifest.write_text(json.dumps(draft))
    assert main(["verify", "--include", "models", "--assets", str(tmp_path),
                 "--manifest", str(manifest)]) == 1
    assert "checkpoint pins are pending" in capsys.readouterr().err


@pytest.mark.parametrize("role", (0, 1))
def test_reviewed_nested_checkpoint(tmp_path, role):
    release = load_release()
    layout = tmp_path / "staging"
    model = release.models["convnext"]
    name = "purged_group_cv/role-a/seed-42/epoch160.safetensors"
    source = layout / "02_HuggingFace" / model.folder / name
    source.parent.mkdir(parents=True)
    data = b"checksum-only staging fixture"
    source.write_bytes(data)
    artifact = Fold(name, hashlib.sha256(data).hexdigest(), len(data))
    checked = replace(model, folds={role: artifact})
    release = replace(release, models={"convnext": checked})
    client = Assets(release, tmp_path / "cache", local_release=layout, offline=True)
    output = client.checkpoint("convnext", role)
    assert output == tmp_path / "cache" / release.version / "models" / model.folder / name
    assert output.read_bytes() == data


@pytest.mark.parametrize("name", ("../weights.safetensors", "/weights.safetensors",
                                  "role/../../weights.safetensors", "role//weights.safetensors"))
def test_reviewed_rejects_escaping_checkpoint(tmp_path, name):
    release = load_release()
    model = release.models["convnext"]
    item = replace(model, folds={0: Fold(name, "f" * 64, 1)})
    client = Assets(replace(release, models={"convnext": item}), Path(tmp_path), offline=True)
    with pytest.raises(AssetError, match="asset name"):
        client.checkpoint("convnext", 0)
