"""Decode and score each held-out image with its assigned checkpoint."""

import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from typing import Any

from torch import set_num_threads
from tqdm import tqdm

from steelgraph._parallel import ordered_map
from steelgraph.config import (
    EVALUATION_BATCH_SIZE,
    MODEL_NAMES,
    component,
    default_workers,
)
from steelgraph.data import FoldSplit, load_json, principal_folds
from steelgraph.evaluation.graph_metrics import score_state
from steelgraph.graphs import decode
from steelgraph.graphs.refine import R3

from .inference import probabilities
from .network import load_model, resolve_device
from .overlay import save_overlay

Record = dict[str, Any]


def _predict_case(job: tuple, *, overlay_dir: Path | None) -> Record:
    (frame, image, sample), (size, line, _) = job
    if list(size) != sample["dimensions"]:
        raise ValueError(f"Original image dimensions differ for {frame}")
    states = decode(line, size)
    if overlay_dir is not None:
        save_overlay(image, states, overlay_dir / f"{component(frame)}.png")
    raw = score_state(states["raw"], sample)
    same_graph = states["raw"]["graph"] == states[R3]["graph"]
    refined = score_state(states[R3], sample, raw if same_graph else None)
    return {
        "frame": frame,
        "states": states,
        "scores": {"raw": raw, R3: refined},
    }


def _predict_fold(
    dataset: Path,
    samples: dict[str, Record],
    split: FoldSplit,
    network,
    batch_size: int,
    overlay_dir: Path | None,
    workers: int,
):
    cases = [
        (frame, dataset / samples[frame]["image"], samples[frame])
        for frame in split.held
    ]
    maps = probabilities(network, [path for _, path, _ in cases], batch_size)
    predict = partial(_predict_case, overlay_dir=overlay_dir)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        yield from ordered_map(
            pool, predict, zip(cases, maps, strict=True), limit=2 * workers
        )


def _scores(rows: list[Record]) -> Record:
    summary: Record = {"images": len(rows), "frame_mean": {}}
    for stage in ("raw", R3):
        frames = [row[stage] for row in rows]
        metrics = {}
        for metric in frames[0]:
            values = [
                frame[metric] for frame in frames if frame[metric] is not None
            ]
            metrics[metric] = fmean(values) if values else None
        summary["frame_mean"][stage] = metrics
    return summary


def _write_predictions(
    dataset: Path,
    splits: dict[int, FoldSplit],
    weights: dict[str, dict[int, Path]],
    device: str,
    output: Path,
    batch_size: int,
    overlays: bool,
    workers: int,
) -> Record:
    samples = load_json(dataset / "annotations.json")["samples"]
    total = sum(
        len(splits[fold].held) for folds in weights.values() for fold in folds
    )
    scores = {}
    with (
        TemporaryDirectory(dir=output) as temp,
        tqdm(total=total, disable=None, unit="img") as bar,
    ):
        pending = Path(temp) / "predictions.jsonl"
        with pending.open("w", encoding="utf-8") as file:
            for model, folds in sorted(weights.items()):
                model_rows = []
                fold_scores = {}
                for fold, checkpoint in sorted(folds.items()):
                    split = splits[fold]
                    bar.set_description_str(
                        f"{MODEL_NAMES[model]} · fold {fold}/3"
                    )
                    folder = output / "overlays" / model / f"fold-{fold}"
                    network = load_model(model, checkpoint, device)
                    rows = _predict_fold(
                        dataset,
                        samples,
                        split,
                        network,
                        batch_size,
                        folder if overlays else None,
                        workers,
                    )
                    fold_rows = []
                    for row in rows:
                        tagged = {
                            "role": split.role,
                            "model": model,
                            "fold": fold,
                        } | row
                        file.write(json.dumps(tagged, allow_nan=False) + "\n")
                        fold_rows.append(row["scores"])
                        bar.update()
                    fold_scores[fold] = _scores(fold_rows)
                    model_rows.extend(fold_rows)
                    del network
                scores[model] = {"folds": fold_scores, **_scores(model_rows)}
        pending.replace(output / "predictions.jsonl")
    return {"predictions_count": total, "models": scores}


def run_folds(
    dataset: Path,
    weights: dict[str, dict[int, Path]],
    device: str,
    output: Path,
    batch_size: int = EVALUATION_BATCH_SIZE,
    *,
    overlays: bool = False,
    workers: int | None = None,
) -> Record:
    """Run each selected model only on its declared held-out observations."""
    splits = principal_folds(dataset)
    if (
        not weights
        or set(weights) - MODEL_NAMES.keys()
        or any(
            not selected or set(selected) - splits.keys()
            for selected in weights.values()
        )
    ):
        raise ValueError(
            "Select known models with at least one valid fold each"
        )
    workers = default_workers() if workers is None else workers
    if min(workers, batch_size) < 1:
        raise ValueError("Workers and batch size must be positive")
    actual = str(resolve_device(device))
    if actual == "cpu":
        set_num_threads(workers)
    output.mkdir(parents=True, exist_ok=True)
    return {
        "device": actual,
        "batch_size": batch_size,
        **_write_predictions(
            dataset,
            splits,
            weights,
            actual,
            output,
            batch_size,
            overlays,
            workers,
        ),
    }
