"""Fetch one commit of a vendor repo, sparse and shallow, into a directory that never changes afterwards."""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path


def _git(*args, cwd=None) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, timeout=1800)


def fetch(url: str, ref: str, paths: list, root: Path) -> Path:
    """<root>/<repo>@<ref[:12]>/ with only `paths` checked out. ref should be a full commit hash: a tag or branch
    would make the directory name lie once it moves."""
    name = re.sub(r"[^\w.-]+", "_", url.rstrip("/").split("/")[-1].removesuffix(".git"))
    dest = Path(root) / f"{name}@{ref[:12]}"
    if (dest / ".kforge-complete").exists():
        return dest
    tmp = dest.with_name(dest.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    _git("init", "-q", cwd=tmp)
    _git("remote", "add", "origin", url, cwd=tmp)
    _git("sparse-checkout", "set", "--no-cone", *paths, cwd=tmp)
    _git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", ref, cwd=tmp)
    _git("checkout", "-q", "FETCH_HEAD", cwd=tmp)
    (tmp / ".kforge-complete").write_text(ref + "\n")
    shutil.rmtree(dest, ignore_errors=True)
    tmp.rename(dest)
    return dest
