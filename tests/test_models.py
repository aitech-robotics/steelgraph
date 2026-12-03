"""Small synthetic controls for model assembly and RGB preprocessing."""

import numpy as np
import pytest
import torch
from PIL import Image

from steelgraph.cli import resolve_device as resolve_cli_device
from steelgraph.models import (
    create_model,
    load_model,
    prepare,
    resolve_device,
    save_overlay,
)


@pytest.mark.parametrize(
    ("name", "parameters"), [("convnext", 29_065_554), ("resnet18", 12_947_154)]
)
def test_checkpoint_architecture(name, parameters):
    torch.set_num_threads(2)
    model = create_model(name).eval()
    assert sum(value.numel() for value in model.parameters()) == parameters
    with torch.inference_mode():
        both_heads = model(torch.zeros((1, 3, 64, 64)))
    assert both_heads.shape == (1, 2, 64, 64)
    assert torch.isfinite(both_heads).all()


def test_original_rgb_preprocess(tmp_path):
    path = tmp_path / "synthetic.png"
    Image.new("RGB", (50, 25), (255, 0, 0)).save(path)
    size, tensor = prepare(path)
    assert size == (50, 25)
    assert tensor.dtype == torch.float32 and tensor.shape == (3, 448, 448)
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    np.testing.assert_allclose(tensor[:, 224, 224], ([1, 0, 0] - mean) / std)


def test_device_selection_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert str(resolve_device("auto")) == "cpu"
    with pytest.raises(ValueError, match="unavailable"):
        resolve_device("cuda:1")
    assert resolve_cli_device(None) == "cpu"
    with pytest.raises(ValueError, match="unavailable"):
        resolve_cli_device("cuda")


def test_overlay_uses_the_preprocessed_exif_orientation(tmp_path):
    path = tmp_path / "rotation.jpg"
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (90, 30), (200, 200, 200)).save(path, exif=exif)
    size, _ = prepare(path)
    output = tmp_path / "overlay.png"
    states = {
        "border_junction_grouped": {
            "graph": {"vertices": [[0, 0], [200, 280]], "edges": [[0, 1]]}
        }
    }
    save_overlay(path, states, output)
    with Image.open(output) as image:
        assert image.size == size == (30, 90)


def test_invalid_checkpoint_is_reported_as_invalid_input(tmp_path):
    path = tmp_path / "bad.safetensors"
    path.write_bytes(b"not-a-checkpoint")
    with pytest.raises(ValueError, match="Invalid safetensors file"):
        load_model("resnet18", path)
