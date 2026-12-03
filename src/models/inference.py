"""Original RGB preprocessing and FP32 probability inference."""

import os
from collections.abc import Iterator, Sequence
from pathlib import Path

# Albumentations must work without network access.
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

import albumentations as A  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from albumentations.pytorch import ToTensorV2  # noqa: E402

from steelgraph.config import EVALUATION_BATCH_SIZE  # noqa: E402

from .network import CentrelineUNet, load_model  # noqa: E402

INPUT_SIZE = 448
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_TRANSFORM = A.Compose(
    [
        A.Resize(
            height=INPUT_SIZE, width=INPUT_SIZE, interpolation=cv2.INTER_LINEAR
        ),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ]
)


def prepare(path: Path) -> tuple[tuple[int, int], torch.Tensor]:
    """Decode the native image and return its (width, height) and RGB tensor."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode an RGB image from {path}")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return (rgb.shape[1], rgb.shape[0]), _TRANSFORM(image=rgb)["image"]


@torch.inference_mode()
def probabilities(
    model: CentrelineUNet,
    paths: Sequence[Path],
    batch_size: int = EVALUATION_BATCH_SIZE,
) -> Iterator[tuple[tuple[int, int], np.ndarray, np.ndarray]]:
    """Yield the native size and both sigmoid maps for each input in order."""
    if batch_size < 1:
        raise ValueError("Batch size must be at least one")
    device = next(model.parameters()).device
    cv2.setNumThreads(1)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    for start in range(0, len(paths), batch_size):
        samples = [prepare(p) for p in paths[start : start + batch_size]]
        images = torch.stack([tensor for _, tensor in samples])
        images = images.to(device, memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, enabled=False):
            predicted = model(images).sigmoid().cpu().numpy()
        for (size, _), (line, vertex) in zip(samples, predicted, strict=True):
            yield size, line, vertex


def predict_image(
    image_path: Path,
    model: str,
    weights: Path,
    device: str,
) -> dict:
    """Return decoded graph states for one RGB observation."""
    from steelgraph.graphs import decode

    network = load_model(model, weights, device)
    size, line, _ = next(probabilities(network, [image_path], 1))
    return {
        "model": model,
        "device": str(next(network.parameters()).device),
        "dimensions": list(size),
        "coordinate_convention": "448 × 448 lattice, x rightward, y downward",
        "states": decode(line, size),
    }
