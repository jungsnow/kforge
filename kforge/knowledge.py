"""What an agent may read, chosen by the harness by tag, so agents do not spend their budget searching
(Proteus's first knowledge layer spent most of its tokens on lookups)."""
from __future__ import annotations

import subprocess
import tomllib
from pathlib import Path

from .museum import Doc, cards, first_paragraph, split_front_matter

KIND_ORDER = {"lesson": 0, "card": 1, "prior": 2, "external": 3}


def lessons(repo: Path) -> list:
    out = []
    for p in sorted((Path(repo) / "knowledge" / "lessons").glob("*.md")):
        meta, body = split_front_matter(p.read_text())
        if meta:
            out.append(Doc("lesson", meta.get("title", p.stem), p, frozenset(meta.get("tags", [])),
                           meta.get("summary") or first_paragraph(body, "## Situation")))
    return out


def priors(repo: Path) -> list:
    """One Doc per `## ` section of PRIORS.md; a `Tags:` line inside the section gives its tags."""
    path = Path(repo) / "knowledge" / "PRIORS.md"
    if not path.exists():
        return []
    out, title, tags, body = [], None, set(), []

    def close():
        if title:
            out.append(Doc("prior", title, path, frozenset(tags), first_paragraph("\n".join(body), "")))

    for ln in path.read_text().splitlines():
        if ln.startswith("## "):
            close()
            title, tags, body = ln[3:].strip(), set(), []
        elif ln.lower().startswith("tags:"):
            tags = {t.strip() for t in ln.split(":", 1)[1].split(",") if t.strip()}
        else:
            body.append(ln)
    close()
    return out


def sources(repo: Path) -> list:
    path = Path(repo) / "knowledge" / "sources.toml"
    if not path.exists():
        return []
    with open(path, "rb") as f:
        return tomllib.load(f).get("source", [])


def external(repo: Path) -> list:
    """Pinned corpora fetched into third_party/ (see sources.toml); one Doc per declared entry point."""
    out = []
    for s in sources(repo):
        for e in s.get("entries", []):
            p = Path(repo) / "third_party" / s["name"] / e["path"]
            if p.exists():
                out.append(Doc("external", e["title"], p, frozenset(e.get("tags", [])), e.get("summary", "")))
    return out


def fetch(repo: Path) -> list:
    """Sparse, pinned clones of every source into third_party/<name>. Returns the names fetched."""
    done = []
    for s in sources(repo):
        dest = Path(repo) / "third_party" / s["name"]
        if not (dest / ".git").exists():
            subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", s["repo"], str(dest)], check=True)
        subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", "--no-cone", *s["paths"]], check=True)
        subprocess.run(["git", "-C", str(dest), "checkout", "--quiet", s["commit"]], check=True)
        done.append(s["name"])
    return done


def reading_list(repo: Path, tags: set, limit: int = 12) -> list:
    """Docs ranked by tag overlap (lessons first on ties); only docs sharing at least one tag."""
    docs = lessons(repo) + cards(repo) + priors(repo) + external(repo)
    scored = [(len(d.tags & tags), d) for d in docs]
    scored = [(s, d) for s, d in scored if s > 0]
    scored.sort(key=lambda x: (-x[0], KIND_ORDER[x[1].kind], x[1].title))
    return [d for _, d in scored[:limit]]
