"""Where the model bundles live and how the package fetches them.

Bundles are published to a public HuggingFace repo and pinned by commit SHA per
release, so a given htmlsift version always fetches byte-identical files. Fetching
uses hf_hub_download, which caches to the standard HF cache; a local directory can
override the fetch during development.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.utils import EntryNotFoundError

REPO = "koivualeksi/htmlsift-release"
REVISION = "a86f08a9ee595b89a54c144f225672e1cf5f9c4c"   # release commit with both mini/
                         # and base/ bundles. Pin per release so a version fetches byte-
                         # identical files; None (dev only) would track the default branch.

# Bundle filenames. The mini files must match what tools/release.py publishes
# (research-side).
TABLE = "mini-table-int8.onnx"           # table graph, bundles before 0.4.0
HEAD = "mini-head-fABC.onnx"             # single head graph, bundles before 0.4.0
TABLE_Q = "mini-table-int8.npy"          # 0.4.0+: int8 rows [V, r], memory-mapped
TABLE_SCALE = "mini-table-scale.npy"     # 0.4.0+: fp32 per-row scale [V, 1]
HEAD_FWD = "mini-head-fABC-fwd.onnx"     # 0.4.0+: forward half of the BiGRU head
HEAD_BWD = "mini-head-fABC-bwd.onnx"     # 0.4.0+: backward half
TOKENIZER = "tokenizer.json"
TOKENIZER_GZ = "tokenizer.json.gz"   # preferred; bundles without it fall back to TOKENIZER
MANIFEST = "manifest.json"

# The two mini layouts. A pinned REVISION fixes which one is fetched; a local_dir is
# told apart by whether TABLE_Q exists.
MINI_FILES_NPY = {"table_q": TABLE_Q, "table_scale": TABLE_SCALE, "head_fwd": HEAD_FWD,
                  "head_bwd": HEAD_BWD, "tokenizer": TOKENIZER, "manifest": MANIFEST}
MINI_FILES_ONNX = {"table": TABLE, "head": HEAD, "tokenizer": TOKENIZER,
                   "manifest": MANIFEST}

# Each mode's bundle as {logical name -> filename}. Remote layout is <mode>/<filename>.
BUNDLE_FILES = {
    "mini": MINI_FILES_ONNX,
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

    @classmethod
    def from_file(cls, path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        z = d.get("zscore") or {}
        return cls(mode=d["mode"], feats=d.get("feats"), hidden=d.get("hidden"),
                   window=d.get("window", 8192), cap=d.get("cap", 0),
                   zscore_mean=z.get("mean", []), zscore_std=z.get("std", []))


def resolve_bundle(mode, local_dir=None):
    """{logical name -> local file path} for `mode`'s bundle. A local_dir reads the
    files straight off disk (development); otherwise each is pulled from the release
    repo at the pinned revision and cached by huggingface_hub."""
    layout = BUNDLE_FILES[mode]
    if local_dir and mode == "mini":
        layout = MINI_FILES_NPY if (Path(local_dir) / TABLE_Q).exists() else MINI_FILES_ONNX
    files = {k: v for k, v in layout.items() if k != "tokenizer"}
    if local_dir:
        base = Path(local_dir)
        paths = {name: base / fn for name, fn in files.items()}
    else:
        paths = {name: Path(hf_hub_download(REPO, f"{mode}/{fn}", revision=REVISION))
                 for name, fn in files.items()}
    paths["tokenizer"] = _tokenizer_path(mode, local_dir)
    return paths


def _tokenizer_path(mode, local_dir=None):
    """The bundle's gzipped tokenizer if it has one, else the plain tokenizer.json."""
    if local_dir:
        gz = Path(local_dir) / TOKENIZER_GZ
        return gz if gz.exists() else Path(local_dir) / TOKENIZER
    try:
        return Path(hf_hub_download(REPO, f"{mode}/{TOKENIZER_GZ}", revision=REVISION))
    except EntryNotFoundError:
        return Path(hf_hub_download(REPO, f"{mode}/{TOKENIZER}", revision=REVISION))
