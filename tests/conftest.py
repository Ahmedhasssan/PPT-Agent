from dataclasses import replace
from pathlib import Path

import pytest

from pptagent import config


@pytest.fixture
def cfg(tmp_path: Path):
    """The real config.toml, with the output, cache and log folders moved to a temp folder."""
    real = config.load(Path(__file__).resolve().parents[1] / "config.toml")
    temp_paths = config.Paths(output=tmp_path / "output", cache=tmp_path / "cache", logs=tmp_path / "logs")
    return replace(real, paths=temp_paths)
