"""Where the model bundles live and how the package fetches them.

Bundles are published to a public HuggingFace repo and pinned by commit SHA per
release, so a given htmlsift version always fetches byte-identical files. Fetching
uses hf_hub_download, which caches to the standard HF cache; a local directory can
override the fetch during development.
"""
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

REPO = "koivualeksi/htmlsift-release"
REVISION = "86db114fae0c0f7eac86de3c04a6a9493a4893d2"   # release commit with 0.5.0 mini/
                         # and base/ bundles. Pin per release so a version fetches byte-
                         # identical files; None (dev only) would track the default branch.

# Bundle filenames. The mini files must match what tools/release.py publishes
# (research-side).
TABLE = "mini-table-int8.onnx"           # table graph, bundles before 0.4.0
HEAD = "mini-head-fABC.onnx"             # single head graph, bundles before 0.4.0
TABLE_Q = "mini-table-int8.npy"          # 0.4.0+: int8 rows [V, r], memory-mapped
TABLE_Q4 = "mini-table-q4.npy"           # 0.5.0+: packed uint8 int4-asym [V, r/2], memory-mapped
TABLE_SCALE = "mini-table-scale.npy"     # 0.4.0+: fp32 (int8) or fp16 (int4) scale [V, 1]
TABLE_MIN = "mini-table-min.npy"         # 0.5.0+: fp16 per-row min [V, 1]
HEAD_FWD = "mini-head-fABC-fwd.onnx"     # 0.4.0+: forward half of the BiGRU head
HEAD_BWD = "mini-head-fABC-bwd.onnx"     # 0.4.0+: backward half
STRUCT_ONNX = "mini-struct.onnx"         # 0.5.0 ONNX StructNet (legacy)
HEAD_NPZ = "mini-head-fp16.npz"          # 0.5.0+: pure-NumPy fp16 StructNet + BiGRU head
TOKENIZER = "tokenizer.json"
TOKENIZER_GZ = "tokenizer.json.gz"   # preferred; bundles without it fall back to TOKENIZER
MANIFEST = "manifest.json"

# The mini layouts. A pinned REVISION fixes which one is fetched; a local_dir is
# told apart by which files exist.
MINI_FILES_STRUCT_NP = {"table_q4": TABLE_Q4, "table_scale": TABLE_SCALE, "table_min": TABLE_MIN,
                        "head_npz": HEAD_NPZ, "tokenizer": TOKENIZER, "manifest": MANIFEST}
MINI_FILES_STRUCT = {"table_q4": TABLE_Q4, "table_scale": TABLE_SCALE, "table_min": TABLE_MIN,
                     "struct_onnx": STRUCT_ONNX, "head_fwd": HEAD_FWD, "head_bwd": HEAD_BWD,
                     "tokenizer": TOKENIZER, "manifest": MANIFEST}
MINI_FILES_NPY = {"table_q": TABLE_Q, "table_scale": TABLE_SCALE, "head_fwd": HEAD_FWD,
                  "head_bwd": HEAD_BWD, "tokenizer": TOKENIZER, "manifest": MANIFEST}
MINI_FILES_ONNX = {"table": TABLE, "head": HEAD, "tokenizer": TOKENIZER,
                   "manifest": MANIFEST}

# Each mode's bundle as {logical name -> filename}. Remote layout is <mode>/<filename>.
BUNDLE_FILES = {
    "mini": MINI_FILES_STRUCT_NP,
    "base": {"config": "config.json", "weights": "weights.pt",
             "tokenizer": TOKENIZER, "manifest": MANIFEST},
}


@dataclass
class Manifest:
    """The per-model config that travels in the bundle (feats spec + z-score stats +
    sizes), read from manifest.json so the package needs no torch to load it."""
    mode: str
    feats: str | None = None
    hidden: int | None = None
    window: int = 8192
    cap: int = 0
    zscore_mean: list = field(default_factory=list)
    zscore_std: list = field(default_factory=list)
    arch: str | None = None
    strip_md: bool = False

    @classmethod
    def from_file(cls, path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        z = d.get("zscore") or {}
        return cls(mode=d["mode"], feats=d.get("feats"), hidden=d.get("hidden"),
                   window=d.get("window", 8192), cap=d.get("cap", 0),
                   zscore_mean=z.get("mean", []), zscore_std=z.get("std", []),
                   arch=d.get("arch"), strip_md=bool(d.get("strip_md", False)))


def _hf_hub_cache():
    """Standard huggingface_hub cache dir, resolved without importing huggingface_hub."""
    if hub := os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE"):
        return Path(os.path.expandvars(hub)).expanduser()
    if home := os.environ.get("HF_HOME"):
        return Path(os.path.expandvars(home)).expanduser() / "hub"
    xdg = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return Path(xdg) / "huggingface" / "hub"


def _cached_bundle(mode, layout):
    """Cached snapshot paths for `mode` if every file is on disk, else None.
    Lets warm runs skip importing huggingface_hub (~0.6 s of cold-start import time)."""
    if not REVISION:
        return None
    snap = _hf_hub_cache() / f"models--{REPO.replace('/', '--')}" / "snapshots" / REVISION / mode
    files = {k: v for k, v in layout.items() if k != "tokenizer"}
    paths = {name: snap / fn for name, fn in files.items()}
    if not all(p.is_file() for p in paths.values()):
        return None
    gz = snap / TOKENIZER_GZ
    tok = gz if gz.is_file() else snap / TOKENIZER
    if not tok.is_file():
        return None
    paths["tokenizer"] = tok
    return paths


def _hf_download(repo, filename, revision=None):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, filename, revision=revision)


def resolve_bundle(mode, local_dir=None):
    """{logical name -> local file path} for `mode`'s bundle. A local_dir reads the
    files straight off disk (development); otherwise a warm HF cache is read directly
    and missing files are pulled from the release repo at the pinned revision."""
    layout = BUNDLE_FILES[mode]
    if local_dir and mode == "mini":
        base_dir = Path(local_dir)
        if (base_dir / TABLE_Q4).exists() and (base_dir / HEAD_NPZ).exists():
            layout = MINI_FILES_STRUCT_NP
        elif (base_dir / TABLE_Q4).exists():
            layout = MINI_FILES_STRUCT
        elif (base_dir / TABLE_Q).exists():
            layout = MINI_FILES_NPY
        else:
            layout = MINI_FILES_ONNX
    if local_dir:
        base = Path(local_dir)
        files = {k: v for k, v in layout.items() if k != "tokenizer"}
        paths = {name: base / fn for name, fn in files.items()}
        paths["tokenizer"] = _tokenizer_path(mode, local_dir)
        return paths
    if cached := _cached_bundle(mode, layout):
        return cached
    files = {k: v for k, v in layout.items() if k != "tokenizer"}
    paths = {name: Path(_hf_download(REPO, f"{mode}/{fn}", revision=REVISION))
             for name, fn in files.items()}
    paths["tokenizer"] = _tokenizer_path(mode)
    return paths


def _tokenizer_path(mode, local_dir=None):
    """The bundle's gzipped tokenizer if it has one, else the plain tokenizer.json."""
    if local_dir:
        gz = Path(local_dir) / TOKENIZER_GZ
        return gz if gz.exists() else Path(local_dir) / TOKENIZER
    from huggingface_hub.utils import EntryNotFoundError
    try:
        return Path(_hf_download(REPO, f"{mode}/{TOKENIZER_GZ}", revision=REVISION))
    except EntryNotFoundError:
        return Path(_hf_download(REPO, f"{mode}/{TOKENIZER}", revision=REVISION))
