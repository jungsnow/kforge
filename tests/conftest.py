import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def repo(tmp_path):
    """An empty repo layout with one demo op."""
    op = tmp_path / "ops" / "demo"
    (op / "checkpoints" / "00-base").mkdir(parents=True)
    (op / "checkpoints" / "00-base" / "kernel.cu").write_text("// cost: 100\n__global__ void k() {}\n")
    (op / "op.toml").write_text(textwrap.dedent("""
        name = "demo"
        title = "Demo op"
        arch = "gfx942"
        lang = "hip"
        editable = ["kernel.cu"]
        tags = ["attention"]
        start = "checkpoints/00-base"
        target_cases = ["P8K_s2*"]

        [gates]
        min_gain = 0.02

        [node]
        harness = "x"

        [confirm]
        seeds = [1, 2]
    """))
    (tmp_path / "museum").mkdir()
    (tmp_path / "knowledge" / "lessons").mkdir(parents=True)
    return tmp_path


@pytest.fixture
def kb(repo):
    """The files a prompt needs: the attempt rules and the op contract."""
    (repo / "prompts").mkdir()
    (repo / "prompts" / "attempt.md").write_text("RULES")
    (repo / "ops" / "demo" / "CONTRACT.md").write_text("CONTRACT")
    return repo
