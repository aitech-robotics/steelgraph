"""Check the held-out runtime against a small reviewed-schema dataset."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from steelgraph import cli
from steelgraph.graphs import decode
from steelgraph.models import folds as runtime


def _dataset(root: Path, probability: np.ndarray) -> Path:
    dataset = root / "dataset"
    dataset.mkdir()
    dimensions = (68, 34)
    graph = decode(probability, dimensions)["raw"]["graph"]
    frame_ids = ["SG-001", "SG-002", "SG-003"]
    samples = {}
    for frame in frame_ids:
        image = f"{frame}.jpg"
        Image.new("RGB", dimensions).save(dataset / image)
        samples[frame] = {
            "image": image,
            "dimensions": list(dimensions),
            "graph": graph,
        }
    roles = {
        f"cv_all_{fold:02d}": {
            "protocol": "purged_group_cv",
            "train": [image for image in frame_ids if image != held],
            "held": [held],
        }
        for fold, held in enumerate(frame_ids, 1)
    }
    manifests = {
        "annotations.json": {"samples": samples},
        "splits.json": {"schema_version": 2, "roles": roles},
    }
    for name, manifest in manifests.items():
        (dataset / name).write_text(json.dumps(manifest), encoding="utf-8")
    return dataset


def test_run_scores_only_the_selected_held_out_fold(tmp_path, monkeypatch):
    prob = np.zeros((448, 448), dtype=np.float32)
    prob[220:225, 70:360] = 0.99
    dataset = _dataset(tmp_path, prob)
    calls = []

    def load_model(model, checkpoint, device):
        calls.append((model, checkpoint, device))
        return object()

    def probabilities(network, paths, batch_size):
        assert len(paths) == 1
        assert paths[0].name == "SG-002.jpg"
        assert batch_size == 3
        yield (68, 34), prob, prob

    monkeypatch.setattr(runtime, "load_model", load_model)
    monkeypatch.setattr(runtime, "probabilities", probabilities)
    checkpoint = tmp_path / "fold-2.safetensors"
    output = tmp_path / "output"
    scores = runtime.run_folds(
        dataset,
        {"convnext": {2: checkpoint}},
        "cpu",
        output,
        overlays=True,
        workers=1,
    )

    assert scores["device"] == "cpu"
    assert scores["predictions_count"] == 1
    assert scores["models"]["convnext"]["folds"][2]["images"] == 1
    assert scores["models"]["convnext"]["frame_mean"]["raw"]["edge_f1_15"] == 1
    assert calls == [("convnext", checkpoint, "cpu")]
    rows = (
        (output / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    )
    assert len(rows) == 1
    row = json.loads(rows[0])
    assert (row["frame"], row["fold"], row["role"]) == (
        "SG-002",
        2,
        "cv_all_02",
    )
    [overlay] = (output / "overlays").rglob("*.png")
    with Image.open(overlay) as image:
        assert image.size == (68, 34)
        assert image.getbbox() is not None


def test_run_cli_uses_only_dataset_and_requested_checkpoint(
    tmp_path, monkeypatch
):
    calls = []
    sha256 = "a" * 64
    checkpoint = tmp_path / "fold-3.safetensors"
    model = SimpleNamespace(
        revision="a" * 40, folds={3: SimpleNamespace(sha256=sha256)}
    )
    release = SimpleNamespace(
        dataset_version="1.0.0",
        archives={"dataset": SimpleNamespace(sha256=sha256)},
        models={"resnet18": model},
    )
    client = SimpleNamespace(release=release, root=tmp_path / "cache")
    monkeypatch.setattr(cli, "_client", lambda args: client)

    def download(client_arg, archives, checkpoints, workers):
        assert client_arg is client
        assert archives == ["dataset"]
        assert checkpoints == {"resnet18": (3,)}
        assert workers == 1
        return {"dataset": dataset}, {"resnet18": {3: checkpoint}}

    def run(dataset_arg, weights, device, destination, batch_size, **options):
        calls.append((dataset_arg, weights, device, destination, options))
        assert batch_size == 3
        return {"predictions_count": 1}

    monkeypatch.setattr(cli, "_release_assets", download)
    monkeypatch.setattr(runtime, "run_folds", run)
    dataset = tmp_path / "dataset"
    output = tmp_path / "output"
    assert (
        cli.main(
            [
                "run",
                "--device",
                "cpu",
                "--model",
                "resnet18",
                "--fold",
                "3",
                "--workers",
                "1",
                "--overlays",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    [(_, _, _, stage, _)] = calls
    assert stage.parent.parent == output.parent
    assert not stage.exists()
    assert calls == [
        (
            dataset,
            {"resnet18": {3: checkpoint}},
            "cpu",
            stage,
            {"overlays": True, "workers": 1},
        )
    ]
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["dataset_version"] == "1.0.0"
    assert metrics["checkpoints"]["resnet18"]["3"]["sha256"] == sha256

    assert cli.main(["run", "--device", "cpu", "--output", str(output)]) == 1
    assert len(calls) == 1
    assert json.loads((output / "metrics.json").read_text()) == metrics
