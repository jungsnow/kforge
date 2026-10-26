"""Every museum card follows museum/README.md: front matter fields, vocabulary tags, five bullets per technique."""
import re

import pytest

from conftest import REPO
from kforge.museum import TAG_FIELDS, split_front_matter

CARDS = sorted((REPO / "museum").glob("*/CARD.md"))
REQUIRED = ("title", "slug", "repo", "commit", "paths", "license", "arch", "lang", "ops", "bottleneck", "techniques",
            "numbers", "curated")
BULLETS = ("**Situation:**", "**Action:**", "**Where:**", "**Evidence:**", "**Pitfalls:**")


def vocabulary() -> dict:
    vocab = {}
    for line in (REPO / "museum" / "README.md").read_text().splitlines():
        m = re.match(r"\| `(\w+)` \| (.*) \|$", line)
        if m:
            vocab[m.group(1)] = set(re.findall(r"`([\w.-]+)`", m.group(2)))
    return vocab


@pytest.mark.parametrize("path", CARDS, ids=[p.parent.name for p in CARDS])
def test_card(path):
    meta, body = split_front_matter(path.read_text())
    missing = [k for k in REQUIRED if k not in meta]
    assert not missing, f"missing front matter: {missing}"
    assert meta["slug"] == path.parent.name
    vocab = vocabulary()
    for f in TAG_FIELDS:
        values = [meta[f]] if isinstance(meta[f], str) else meta[f]
        unknown = set(values) - vocab[f]
        assert not unknown, f"{f}: {unknown} not in the museum/README.md vocabulary"
    sections = re.split(r"^### ", body.split("## Techniques", 1)[1].split("\n## ", 1)[0], flags=re.M)[1:]
    assert sections, "no techniques"
    for s in sections:
        absent = [b for b in BULLETS if b not in s]
        assert not absent, f"technique {s.splitlines()[0]!r} lacks {absent}"
