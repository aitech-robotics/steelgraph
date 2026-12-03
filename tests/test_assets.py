"""Synthetic tests for archive safety, splits and offline use."""

import hashlib
import json
import stat
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import pytest

from steelgraph.assets import sha256_file, unpack
from steelgraph.cli import main, resolve_device
from steelgraph.config import AssetError


def _write_archive(
    directory: Path, prefix: str, files: dict[str, bytes]
) -> dict[str, str | int]:
    zip_path = directory / f"{prefix}.zip"
    with ZipFile(zip_path, "w") as archive:
        for path, content in files.items():
            archive.writestr(f"{prefix}/{path}", content)
    tree = "".join(
        f"{hashlib.sha256(files[name]).hexdigest()}  {name}\n"
        for name in sorted(files)
    )
    return {
        "filename": zip_path.name,
        "sha256": sha256_file(zip_path),
        "bytes": zip_path.stat().st_size,
        "extracted_bytes": sum(len(content) for content in files.values()),
        "tree_sha256": hashlib.sha256(tree.encode()).hexdigest(),
    }


@pytest.fixture
def local_release(tmp_path):
    staging = tmp_path / "release"
    zenodo = staging / "zenodo" / "test-dataset"
    zenodo.mkdir(parents=True)
    split = {"fits": {}, "evaluation_roles": {}, "guard_pairs": []}
    samples = {"fit-id": {}}
    for fold in (1, 2, 3):
        role = f"p3_extended_{fold:02d}"
        sample = f"held-{fold}"
        samples[sample] = {}
        split["fits"][role] = {"fit": ["fit-id"]}
        split["evaluation_roles"][role] = {
            "protocol": "P3/P5",
            "fit_id": role,
            "held": [sample],
        }
    archives = {
        "dataset": _write_archive(
            zenodo,
            "dataset",
            {
                "annotations.json": json.dumps({"samples": samples}).encode(),
                "splits.json": json.dumps(split).encode(),
            },
        ),
        "evaluation": _write_archive(
            zenodo,
            "evaluation",
            {
                "results.json": b'{"value":100}',
            },
        ),
    }
    folder = staging / "huggingface" / "test-model"
    folder.mkdir(parents=True)
    model = folder / "fold-1.safetensors"
    # The archive cache checks bytes, before the model loader examines the file.
    model.write_bytes(b"fixture")
    manifest = {
        "schema_version": 1,
        "version": "fixture",
        "github_url": None,
        "article_doi": None,
        "zenodo": {
            "record": None,
            "doi": None,
            "folder": zenodo.name,
            "archives": archives,
        },
        "models": {
            "convnext": {
                "folder": folder.name,
                "repository": None,
                "revision": None,
                "folds": {
                    "1": {
                        "filename": model.name,
                        "sha256": sha256_file(model),
                        "bytes": model.stat().st_size,
                    },
                },
            },
        },
    }
    path = tmp_path / "release.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return staging, [
        "--manifest",
        str(path),
        "--assets",
        str(tmp_path / "cache"),
    ]


def test_local_staging_and_offline(local_release, monkeypatch, capsys):
    staging, flags = local_release

    def unexpected_network(*_args, **_kwargs):
        pytest.fail(
            "Network contacted during local staging or offline verification"
        )

    monkeypatch.setattr("steelgraph.assets.urlopen", unexpected_network)
    assert main(["download", *flags, "--local-release", str(staging)]) == 0
    assert main(["verify", *flags]) == 0
    assert "Fold 3: 1 fit / 1 held" in capsys.readouterr().out
    assert main(["download", *flags, "--offline"]) == 0


def test_corrupt_expanded_asset_rejected(local_release, capsys):
    staging, flags = local_release
    assert main(["download", *flags, "--local-release", str(staging)]) == 0
    bad_file = Path(flags[-1]) / "fixture" / "dataset" / "extra.tmp"
    bad_file.touch()
    assert main(["verify", *flags]) == 1
    assert "Corrupt cache" in capsys.readouterr().err


@pytest.mark.parametrize(
    "member",
    [
        "../outside",
        "dataset/../../outside",
        "/dataset/file",
        "dataset/../safe",
        "dataset/C:/fake",
        "dataset/fake\\file",
    ],
)
def test_traversal_rejected(tmp_path, member):
    target = tmp_path / "cache"
    target.mkdir()
    with ZipFile(tmp_path / "bad.zip", "w") as archive:
        archive.writestr(member, b"x")
    with pytest.raises(AssetError, match="unsafe ZIP"):
        unpack(tmp_path / "bad.zip", target, "dataset", 1)
    assert not tuple(target.iterdir())


def test_symlink_rejected(tmp_path):
    link = ZipInfo("dataset/symlink")
    link.create_system = 3
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    with ZipFile(tmp_path / "bad.zip", "w") as archive:
        archive.writestr(link, "/etc/hosts")
    with pytest.raises(AssetError, match="Non-regular"):
        unpack(tmp_path / "bad.zip", tmp_path, "dataset", 10)


def test_archive_expanded_size_limit(tmp_path):
    archive = tmp_path / "large.zip"
    with ZipFile(archive, "w") as handle:
        handle.writestr("dataset/array", b"01234")
    with pytest.raises(AssetError, match="expanded size"):
        unpack(archive, tmp_path, "dataset", 2)


def test_cpu_device_and_invalid_cuda():
    assert resolve_device("cpu") == "cpu"
    with pytest.raises(ValueError, match="CUDA"):
        resolve_device("cuda:-1")


@pytest.mark.parametrize(
    "command",
    [
        ["predict", "observation.jpg", "--fold", "2", "--weights", "x.safetensors"],
        ["verify", "--offline"],
    ],
)
def test_redundant_checkpoint_and_offline_flags_rejected(command):
    with pytest.raises(SystemExit) as result:
        main(command)
    assert result.value.code == 2


def test_default_worker_count(monkeypatch):
    from steelgraph.config import default_workers

    monkeypatch.setattr("os.sched_getaffinity", lambda _pid: set(range(21)))
    assert default_workers() == 10


@pytest.mark.parametrize(
    "command", [
        ["run"],
        ["predict", "observation.jpg"],
        ["download"],
        ["verify"],
    ]
)
def test_rejects_nonpositive_worker_count(command, capsys):
    assert main([*command, "--workers", "0"]) == 1
    assert "--workers must be at least one" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("output_name", "overlay_name"),
    [
        ("image.jpeg", None),
        ("fold-1.safetensors", None),
        (None, "fold-1.safetensors"),
        ("out.json", "out.json"),
        ("image-alias.jpeg", None),
    ],
)
def test_predict_rejects_output_aliases(
    tmp_path, monkeypatch, capsys, output_name, overlay_name
):
    image = tmp_path / "image.jpeg"
    weights = tmp_path / "fold-1.safetensors"
    image.write_bytes(b"input")
    weights.write_bytes(b"checkpoint")
    (tmp_path / "image-alias.jpeg").symlink_to(image)
    # Reject the arguments before constructing a network.
    monkeypatch.setattr(
        "steelgraph.models.predict_image",
        lambda *_args, **_kwargs: pytest.fail("Inference started"),
    )
    args = [
        "predict",
        str(image),
        "--weights",
        str(weights),
        "--device",
        "cpu",
    ]
    if output_name is not None:
        args += ["--output", str(tmp_path / output_name)]
    if overlay_name is not None:
        args += ["--overlay", str(tmp_path / overlay_name)]
    assert main(args) == 1
    assert "outputs must differ" in capsys.readouterr().err
    assert image.read_bytes() == b"input"
    assert weights.read_bytes() == b"checkpoint"
