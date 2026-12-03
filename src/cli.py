"""SteelGraph command-line interface."""

import argparse
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from steelgraph.assets import Assets, default_assets
from steelgraph.config import (
    EVALUATION_BATCH_SIZE,
    MODEL_NAMES,
    default_workers,
    load_release,
)
from steelgraph.data import principal_folds
from steelgraph.reporting import json_text, write_text

MODELS = tuple(MODEL_NAMES)
ASSET_SETS = ("all", "dataset", "evaluation", "models")


def resolve_device(device: str | None) -> str:
    """Resolve a Torch device and reject unusable explicit CUDA requests."""
    if device is None:
        device = "auto"
    if device == "cpu":
        return "cpu"
    if device != "auto" and not re.fullmatch(r"cuda(?::[0-9]+)?", device):
        raise ValueError(
            "Use --device cpu, auto, cuda, or a CUDA index like cuda:0."
        )
    try:
        from steelgraph.models.network import resolve_device as select_device
    except ImportError as error:
        raise ValueError(f"Cannot load model dependencies: {error}") from error
    return str(select_device(device))


def _asset_flags(
    parser: argparse.ArgumentParser, *, offline_only=False
) -> None:
    parser.add_argument(
        "--assets",
        type=Path,
        default=default_assets(),
        help="Directory for verified cached assets",
    )
    parser.add_argument(
        "--manifest", type=Path, help="Override the packaged release manifest"
    )
    parser.add_argument(
        "--local-release",
        type=Path,
        help="Stage assets from the local release directory",
    )
    if offline_only:
        parser.set_defaults(offline=True)
    else:
        parser.add_argument(
            "--offline", action="store_true", help="Disable all asset downloads"
        )


def _worker_flag(
    parser: argparse.ArgumentParser, label: str = "Parallel jobs"
) -> None:
    parser.add_argument(
        "--workers",
        type=int,
        metavar="N",
        help=f"{label} (default: half the available logical CPUs)",
    )


def _worker_count(value: int | None) -> int:
    if value is not None and value < 1:
        raise ValueError("--workers must be at least one.")
    return default_workers() if value is None else value


def _make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="steelgraph",
        description="Centreline reconstruction and offline research evaluation.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("download", "verify"):
        command = commands.add_parser(
            name, help=f"{name.capitalize()} release assets"
        )
        _asset_flags(command, offline_only=name == "verify")
        _worker_flag(command)
        command.add_argument("--include", choices=ASSET_SETS, default="all")
    predict = commands.add_parser("predict", help="Reconstruct one RGB image")
    _asset_flags(predict)
    _worker_flag(predict, "Torch threads for CPU inference")
    predict.add_argument("image", type=Path)
    predict.add_argument("--model", choices=MODELS, default="convnext")
    checkpoint = predict.add_mutually_exclusive_group()
    checkpoint.add_argument(
        "--fold", type=int, choices=(1, 2, 3), help="Principal evaluation fold"
    )
    checkpoint.add_argument(
        "--weights", type=Path, help="Local safetensors override"
    )
    predict.add_argument("--device", help="Inference device (default: auto)")
    predict.add_argument(
        "--output",
        type=Path,
        help="Write JSON to a file instead of standard output",
    )
    predict.add_argument(
        "--overlay", type=Path, help="Save one graph-overlay image"
    )
    run = commands.add_parser(
        "run", help="Run held-out inference and score dataset predictions"
    )
    _asset_flags(run)
    _worker_flag(run)
    run.add_argument("--model", choices=(*MODELS, "all"), default="convnext")
    run.add_argument("--fold", choices=("all", "1", "2", "3"), default="all")
    run.add_argument("--device", help="Use auto, cpu, cuda, or cuda:N")
    run.add_argument(
        "--batch-size",
        type=int,
        default=EVALUATION_BATCH_SIZE,
        help=f"Images per inference batch (default: {EVALUATION_BATCH_SIZE})",
    )
    run.add_argument(
        "--overlays",
        action="store_true",
        help="Save native-size refined graph overlays",
    )
    run.add_argument(
        "--output",
        type=Path,
        default=Path("outputs"),
        help="Directory for graph predictions and scores (default: outputs)",
    )
    return parser


def _client(args: argparse.Namespace) -> Assets:
    return Assets(
        load_release(args.manifest),
        args.assets,
        local_release=args.local_release,
        offline=args.offline,
    )


def _release_assets(
    client: Assets, archives: list[str], checkpoints: dict, workers: int
) -> tuple[dict, dict]:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        data = {name: pool.submit(client.archive, name) for name in archives}
        weights = {
            model: {
                fold: pool.submit(client.checkpoint, model, fold)
                for fold in folds
            }
            for model, folds in checkpoints.items()
        }
        return (
            {name: job.result() for name, job in data.items()},
            {
                model: {fold: job.result() for fold, job in folds.items()}
                for model, folds in weights.items()
            },
        )


def _stage(client: Assets, include: str, workers: int) -> None:
    archives = []
    if include in {"all", "dataset"}:
        archives.append("dataset")
    if include in {"all", "evaluation"}:
        archives.append("evaluation")
    checkpoints = (
        {
            name: sorted(spec.folds)
            for name, spec in client.release.models.items()
        }
        if include in {"all", "models"}
        else {}
    )
    if include in {"all", "models"} and any(
        not checkpoint for checkpoint in checkpoints.values()
    ):
        raise ValueError("The reviewed checkpoint pins are pending.")
    data, weights = _release_assets(client, archives, checkpoints, workers)
    if "dataset" in data:
        for fold, split in principal_folds(data["dataset"]).items():
            print(f"Fold {fold}: {len(split.fit)} fit / {len(split.held)} held")
        print("Dataset integrity verified.")
    if "evaluation" in data:
        print("Evaluation archive integrity verified.")
    if weights:
        count = sum(len(folds) for folds in weights.values())
        print(f"Verified {count} model checkpoints.")


def _check_prediction_destinations(
    image: Path,
    weights: Path,
    graph_output: Path | None,
    overlay: Path | None,
) -> None:
    occupied = [image.resolve(), weights.resolve()]
    for path in (graph_output, overlay):
        if path is None:
            continue
        target = path.resolve()
        if any(
            target == existing
            or (
                target.is_file()
                and existing.is_file()
                and target.samefile(existing)
            )
            for existing in occupied
        ):
            raise ValueError(
                "Prediction and overlay outputs must differ from each other "
                "and from the input image and checkpoint."
            )
        occupied.append(target)


def _predict(args: argparse.Namespace, client: Assets, workers: int) -> None:
    from steelgraph.models import predict_image

    device = resolve_device(args.device)
    if device == "cpu":
        from torch import set_num_threads

        set_num_threads(workers)
    default = 0 if 0 in client.release.models[args.model].folds else 1
    fold = (args.fold or default) if args.weights is None else None
    if fold == 0:
        source = "all-permitted inference checkpoint"
    else:
        source = f"fold {fold}" if fold is not None else "local checkpoint"
    print(f"Device: {device}. Model: {args.model}, {source}.", file=sys.stderr)
    weights = (
        args.weights if fold is None else client.checkpoint(args.model, fold)
    )
    if weights.suffix != ".safetensors":
        raise ValueError("Provide a .safetensors checkpoint for --weights.")
    _check_prediction_destinations(
        args.image, weights, args.output, args.overlay
    )
    graphs = predict_image(args.image, args.model, weights, device)
    if args.overlay:
        from steelgraph.models import save_overlay

        save_overlay(args.image, graphs["states"], args.overlay)
    payload = json_text(
        {
            "model": args.model,
            "fold": fold,
            "device": device,
            "graphs": graphs,
        }
    )
    if args.output:
        write_text(args.output, payload)
    else:
        print(payload, end="")


def _run(args: argparse.Namespace, client: Assets, workers: int) -> None:
    from steelgraph.models.folds import run_folds

    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive.")
    output = args.output.resolve()
    if output.is_relative_to(client.root.resolve()):
        raise ValueError("Select an output directory outside the asset cache.")
    if args.output.is_symlink() or (
        output.exists() and (not output.is_dir() or any(output.iterdir()))
    ):
        raise ValueError("Choose a new or empty --output directory.")
    device = resolve_device(args.device)
    models = MODELS if args.model == "all" else (args.model,)
    folds = (1, 2, 3) if args.fold == "all" else (int(args.fold),)
    names = ", ".join(MODEL_NAMES[model] for model in models)
    print(f"Inference on {device} | {names}", file=sys.stderr)
    data, weights = _release_assets(
        client, ["dataset"], dict.fromkeys(models, folds), workers
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "results"
        result = run_folds(
            data["dataset"],
            weights,
            device,
            stage,
            args.batch_size,
            overlays=args.overlays,
            workers=workers,
        )
        result["dataset_version"] = client.release.dataset_version
        result["dataset_sha256"] = client.release.archives["dataset"].sha256
        result["checkpoints"] = {
            model: {
                fold: {
                    "revision": client.release.models[model].revision,
                    "sha256": client.release.models[model].folds[fold].sha256,
                }
                for fold in folds
            }
            for model in models
        }
        write_text(stage / "metrics.json", json_text(result))
        stage.rename(output)
    print(
        f"Scored {result['predictions_count']} predictions. "
        f"See {args.output / 'metrics.json'}."
    )


def _dispatch(args: argparse.Namespace) -> None:
    client = _client(args)
    workers = _worker_count(args.workers)
    if args.command in {"download", "verify"}:
        _stage(client, args.include, workers)
    elif args.command == "predict":
        _predict(args, client, workers)
    else:
        _run(args, client, workers)


def main(argv: list[str] | None = None) -> int:
    parser = _make_parser()
    args = parser.parse_args(argv)
    try:
        _dispatch(args)
    except KeyboardInterrupt:
        print("steelgraph: Interrupted.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, BadZipFile) as error:
        print(f"steelgraph: {error}", file=sys.stderr)
        return 1
    return 0
