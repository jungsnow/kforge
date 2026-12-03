"""Mac side of `kforge dev roofline`: unpack the job's capture and write one page per traced launch.

The tar a roofline job leaves (fetched by `evaluate.submit`) holds `manifest.json` (the capture's facts, the
launches and the kernels that left no wave on the traced unit), `inline.json` (`{"<vaddr>": [[file, line], ...]}`,
outermost frame first), one directory per launch in the decoder's format, and the `stats_*.csv` files. The pages,
`report.json` and `index.html` go next to it and are copied to `dev/<op>/roofline/<build sha16>-<case>-<regime>/`."""
from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import tarfile
from pathlib import Path

from .diff import report
from .marks import parse_marks
from .model import load_model
from .page import CSS, render
from .predict import group_bytes, predict, stream_shares
from .timeline import label
from .trace import load_launch

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
MAX_UNITS = 256         # compute units when the cost file does not say (MI355X)


def _unpack(tar_path: Path, out_dir: Path) -> None:
    """Extract every regular file and directory of the tar into out_dir; refuse any member that would leave it."""
    root = out_dir.resolve()
    with tarfile.open(tar_path, "r:*") as tar:
        members = tar.getmembers()
        for m in members:
            target = (root / m.name).resolve()
            if not (m.isfile() or m.isdir()) or (target != root and root not in target.parents):
                raise ValueError(f"{tar_path.name}: member {m.name!r} leaves {out_dir} or is not a plain file")
        for m in members:
            target = root / m.name
            if m.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(m) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)


def _model_path(repo: Path, arch: str, machine: str = "") -> Path:
    """knowledge/machines/<machine>.toml when the host names a machine and the file exists, else <arch>.toml."""
    for name in ([machine] if machine else []) + [arch]:
        for root in (Path(repo), PACKAGE_ROOT):
            p = root / "knowledge" / "machines" / f"{name}.toml"
            if p.exists():
                return p
    raise FileNotFoundError(f"no machine model knowledge/machines/{machine or arch}.toml")


def _resources(manifest: dict, kernel: str) -> dict | None:
    res = manifest.get("resources") or {}
    return next((v for k, v in sorted(res.items()) if kernel and kernel in k), None)


def _index(manifest: dict, pages: list[tuple[str, str]], untraced: list[str], title: str,
           left_out: list[tuple[str, list[tuple[str, str]]]] = ()) -> str:
    esc = html.escape
    facts = (f"case {manifest.get('case')}, regime {manifest.get('regime')}, traced build with "
             f"{manifest.get('debug_flag') or 'the timed flags'}; instruction stream "
             f"{'same as the timed build' if manifest.get('isa_same') else 'NOT checked equal to the timed build'}")
    links = "".join(f'<li><a href="{esc(f)}">{esc(k)}</a></li>' for k, f in pages) or "<li>none</li>"
    miss = "".join(f"<li><code>{esc(k)}</code>: not traced (no wave on the traced compute unit)</li>" for k in untraced)
    gone = "".join(f"<li><code>{esc(k)}</code>: every traced wave was left out<ul>" +
                   "".join(f"<li>{esc(w)}: {esc(why)}</li>" for w, why in waves) + "</ul></li>"
                   for k, waves in left_out)
    err = f"<p>Capture note: {esc(str(manifest['error']))}</p>" if manifest.get("error") else ""
    return (f"<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" "
            f"content=\"width=device-width, initial-scale=1\"><title>{esc(title)}</title><style>{CSS}</style></head>"
            f"<body><main><h1>{esc(title)}</h1><p class=\"facts\">{esc(facts)}</p>{err}<h2>Traced launches</h2>"
            f"<ul>{links}</ul>" + (f"<h2>Launches with every wave left out</h2><ul>{gone}</ul>" if gone else "") +
            (f"<h2>Launches not traced</h2><ul>{miss}</ul>" if miss else "") +
            "</main></body></html>")


def build_pages(repo: Path, op: str, cand: Path, out_dir: Path, res: dict) -> list[Path]:
    """Every page of one roofline job; returns the paths of the copies under dev/<op>/roofline/."""
    out_dir = Path(out_dir)
    names = (res.get("profile") or {}).get("artifacts") or res.get("artifacts") or []
    if res.get("status") != "ok" or not names:
        return []
    for name in names:
        _unpack(out_dir / name, out_dir)
    manifest = json.loads((out_dir / "manifest.json").read_text())
    inline_path = out_dir / "inline.json"
    frames = {int(k): [(f, int(n)) for f, n in v] for k, v in json.loads(inline_path.read_text()).items()} \
        if inline_path.exists() else {}
    target = str(manifest.get("target") or "cand")         # "cand", or the op's pure read: "floor" / "floor@<gx>"
    src = Path(cand) / "kernel.cu"
    marks = parse_marks("kernel.cu", src.read_text()) if src.exists() and target == "cand" else []
    arch = manifest.get("arch", "gfx950")
    path = _model_path(repo, arch, manifest.get("machine") or "")
    model = load_model(path)
    if model.arch != arch:
        raise ValueError(f"{path} is a cost file for {model.arch}, but the capture ran on {arch}")
    units = int(model.value("units")) if "units" in model.params else MAX_UNITS
    case, regime = manifest.get("case", "case"), manifest.get("regime", "regime")
    cold_path = out_dir / "cold.json"       # per kernel: the share of cold-load bytes that reached memory (cold.py)
    cold = json.loads(cold_path.read_text()) if cold_path.exists() else {}
    written, reports, untraced, left_out = [], {}, list(manifest.get("untraced") or []), []
    seen: dict[str, int] = {}
    for la in manifest.get("launches") or []:
        lau = load_launch(out_dir / la["dir"], kernel=la["kernel"])
        if not lau.waves:
            if lau.skipped:              # it had waves, and the decoder did not stitch any of them
                left_out.append((la["kernel"], [(str(w), why) for w, why in lau.skipped]))
            else:
                untraced.append(la["kernel"])
            continue
        lau.cold_scale = float((cold.get(la["kernel"]) or {}).get("scale", 1.0))
        seen[la["kernel"]] = seen.get(la["kernel"], 0) + 1
        name = la["kernel"] if seen[la["kernel"]] == 1 else f"{la['kernel']}-{seen[la['kernel']]}"
        tl = label(lau, marks, frames)
        share = stream_shares(model, int(la.get("grid") or units), units, group_bytes(tl, lau, model))
        rep = report(lau, tl, model, share, _resources(manifest, la["kernel"]))
        rep["stages_by"] = "inline chain" if frames or any(c.frames for c in lau.code) else "innermost line"
        page = render(rep, tl, predict(tl, lau, model, share), f"{name} · {case} · {regime}", launch=lau)
        (out_dir / f"{name}.html").write_text(page)
        reports[name] = rep
        written.append((name, f"{name}.html"))
    (out_dir / "report.json").write_text(json.dumps(reports, indent=1))
    (out_dir / "index.html").write_text(_index(manifest, written, untraced, f"{op} · {case} · {regime}", left_out))
    tag = f"{str(manifest.get('build') or 'unknown')[:16]}-{case}-{regime}" + ("" if target == "cand" else f"-{target}")
    if manifest.get("trace_only"):        # a capture of some kernels only: never the folder of the full capture
        tag += "-only-" + re.sub(r"[^A-Za-z0-9_]+", "+", str(manifest["trace_only"])).strip("+")
    dest = Path(repo) / "dev" / op / "roofline" / tag
    dest.mkdir(parents=True, exist_ok=True)
    keep = ["index.html", "report.json", "manifest.json", *(f for _, f in written), *names]
    keep += ["inline.json"] if inline_path.exists() else []
    keep += ["cold.json"] if cold_path.exists() else []
    for f in keep:
        shutil.copyfile(out_dir / f, dest / f)
    return [dest / "index.html"] + [dest / f for _, f in written]


def main(argv=None) -> list[Path]:
    """Draw the pages of a fetched roofline job again: python -m kforge.roofline.run OP CAND OUT_DIR."""
    ap = argparse.ArgumentParser(prog="python -m kforge.roofline.run", description=main.__doc__)
    ap.add_argument("op")
    ap.add_argument("cand", help="the kernel directory that was traced (its kernel.cu holds the stage marks)")
    ap.add_argument("out", help="the job's local directory: result.json and the fetched tar")
    ap.add_argument("--repo", default=str(PACKAGE_ROOT), help="where dev/<op>/roofline/ goes (default: this repo)")
    a = ap.parse_args(argv)
    res = json.loads((Path(a.out) / "result.json").read_text())
    pages = build_pages(Path(a.repo), a.op, Path(a.cand), Path(a.out), res)
    for p in pages:
        print(f"page: {p}")
    return pages


if __name__ == "__main__":
    main()
