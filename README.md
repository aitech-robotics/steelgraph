# SteelGraph

SteelGraph reconstructs centreline graphs from RGB images of steel structures
for robotic laser cleaning. It compares predicted graphs with annotations and
renders graph overlays at the original image resolution.

![Stages of the SteelGraph method](pipeline.png)

## Data and models

- [SteelGraph on Zenodo](https://doi.org/10.5281/zenodo.24778639) · **1.17 GB** — 356 original RGB images, centreline annotations, evaluation splits and saved results.
- [ConvNeXt-Tiny–U-Net](https://huggingface.co/Sh1lovskiy/steelgraph-convnext-tiny) · **465 MB** — three cross-validation checkpoints and one single-image checkpoint.
- [ResNet-18–U-Net](https://huggingface.co/Sh1lovskiy/steelgraph-resnet18) · **207 MB** — three cross-validation checkpoints and one single-image checkpoint.

## Run

On Linux x86-64 with Python 3.12 and uv, clone the repository and use the CPU profile:

```bash
git clone https://github.com/aitech-robotics/steelgraph.git
cd steelgraph

uv sync --locked --extra cpu --python 3.12
uv run --no-sync steelgraph run --device cpu --model all --overlays
```

From the repository directory, use the CUDA profile for NVIDIA GPUs with a driver
that supports CUDA 12.8:

```bash
uv sync --locked --extra cuda --python 3.12
uv run --no-sync steelgraph run --device cuda --model all --overlays --output outputs-cuda
```

The run command downloads and verifies the dataset and required fold weights,
then reuses the cached files. For both models, these assets total about 635 MB.
Use `--output` to choose a fresh directory or `--fold 1` for one held-out fold.

To process one image with the ConvNeXt-Tiny deployment checkpoint:

```bash
uv run --no-sync steelgraph predict input.jpg --overlay overlay.png
```

To prefetch both archives and all eight checkpoints (about 1,845 MB), run:

```bash
uv run --no-sync steelgraph download
```

Add `--offline` to run or predict once the assets needed by that command are cached.

## Associated manuscript

*CAD-free centreline graph reconstruction and paired-pass planning for robotic laser cleaning of steel structures*. Submitted to *The International Journal of Advanced Manufacturing Technology* (JAMT-D-26-07603).
