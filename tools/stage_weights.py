"""Stage pinned mini weights into src/htmlsift/weights/ for local dev, CI, or wheel builds.

Stdlib only (runs before package dependencies are installed). Reads REPO, REVISION, and
WEIGHTS_SHA256 directly from src/htmlsift/_artifacts.py so digests stay in one place.

    python tools/stage_weights.py                 # copy from warm HF cache or download from HF Hub
    python tools/stage_weights.py --from-dir DIR  # copy from a local bundle directory
    python tools/stage_weights.py --check         # verify staged files without downloading
"""
import argparse
import hashlib
import importlib.util
import os
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEST = ROOT / "src" / "htmlsift" / "weights"


def _load_artifacts():
    spec = importlib.util.spec_from_file_location(
        "_artifacts", ROOT / "src" / "htmlsift" / "_artifacts.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hf_snapshot_dir(repo: str, revision: str) -> Path:
    if hub := os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE"):
        cache = Path(os.path.expandvars(hub)).expanduser()
    elif home := os.environ.get("HF_HOME"):
        cache = Path(os.path.expandvars(home)).expanduser() / "hub"
    else:
        xdg = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
        cache = Path(xdg) / "huggingface" / "hub"
    return cache / f"models--{repo.replace('/', '--')}" / "snapshots" / revision / "mini"


def _download(url: str, dest: Path, expected_sha: str) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out)
        got = _sha256(tmp)
        if got != expected_sha:
            raise RuntimeError(
                f"SHA-256 mismatch for {dest.name}: expected {expected_sha}, got {got}"
            )
        tmp.replace(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Stage pinned mini weights into src/htmlsift/weights/")
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="destination directory")
    ap.add_argument(
        "--from-dir", type=Path, help="copy weights from a local directory instead of HF"
    )
    ap.add_argument("--no-cache", action="store_true", help="ignore local HF hub cache")
    ap.add_argument("--check", action="store_true", help="only verify staged files exist and match")
    args = ap.parse_args(argv)

    art = _load_artifacts()
    repo, revision, digests = art.REPO, art.REVISION, art.WEIGHTS_SHA256
    dest: Path = args.dest

    if args.check:
        missing = []
        for fn, expected in digests.items():
            p = dest / fn
            if not p.is_file():
                missing.append(f"{fn} (missing)")
            elif (got := _sha256(p)) != expected:
                missing.append(f"{fn} (sha256 {got[:12]} != {expected[:12]})")
        if missing:
            print(f"weight check failed in {dest}: {', '.join(missing)}", file=sys.stderr)
            return 1
        print(f"ok: {len(digests)} verified weight files in {dest}")
        return 0

    dest.mkdir(parents=True, exist_ok=True)
    hf_cache_dir = None if args.no_cache else _hf_snapshot_dir(repo, revision)

    for fn, expected in digests.items():
        target = dest / fn
        if target.is_file() and _sha256(target) == expected:
            print(f"  [ok]    {fn}")
            continue
        src = None
        if args.from_dir is not None:
            cand = args.from_dir / fn
            if not cand.is_file():
                raise FileNotFoundError(f"missing {cand}")
            if (got := _sha256(cand)) != expected:
                raise RuntimeError(f"SHA-256 mismatch for {cand}: expected {expected}, got {got}")
            src = cand
        elif hf_cache_dir is not None:
            cand = hf_cache_dir / fn
            if cand.is_file() and _sha256(cand) == expected:
                src = cand
        if src is not None:
            shutil.copyfile(src, target)
            print(f"  [copy]  {fn}")
        else:
            url = f"https://huggingface.co/{repo}/resolve/{revision}/mini/{fn}"
            print(f"  [fetch] {fn}")
            _download(url, target, expected)

    print(f"staged {len(digests)} files into {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
