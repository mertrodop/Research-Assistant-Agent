import shutil
from pathlib import Path

import pytest

FIXTURE_VAULT = Path(__file__).parent / "fixtures" / "vault"
CUTOUT_SLUG = "improved-regularization-of-convolutional-neural-networks-with-cutout"


@pytest.fixture
def vault_dir(tmp_path: Path) -> Path:
    """A private copy of the fixture vault, so a test can inject faults."""
    dst = tmp_path / "vault"
    shutil.copytree(FIXTURE_VAULT, dst)
    return dst
