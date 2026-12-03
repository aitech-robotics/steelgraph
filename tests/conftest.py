"""Schema selection for archived CLI regression fixtures."""

from dataclasses import replace

import pytest

from steelgraph import cli


@pytest.fixture
def legacy_cli_manifest(monkeypatch):
    legacy = replace(cli.load_release(), dataset_version="1.0.0-rc.1")
    monkeypatch.setattr(cli, "load_release", lambda _path: legacy)
