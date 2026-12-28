"""Where the bundled mini model weights live and how the package resolves them.

Release wheels ship the pinned mini weights inside `src/htmlsift/weights/` so
`np.load(..., mmap_mode="r")` reads them straight off disk with zero network access.
The Hugging Face repo (`REPO` at `REVISION`) remains the public weight archive used to
stage weights at build time via `tools/stage_weights.py`. A local `local_dir` can
override the bundled directory during development.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

REPO = "koivualeksi/htmlsift-release"
REVISION = "86db114fae0c0f7eac86de3c04a6a9493a4893d2"   # 0.5.0 mini weights (bundled in 0.6.0)

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"

# Bundle filenames. Must match what tools/release.py publishes (research-side).
TABLE_Q4 = "mini-table-q4.npy"           # packed uint8 int4-asym [V, r/2], memory-mapped
TABLE_SCALE = "mini-table-scale.npy"     # fp16 per-row scale [V, 1]
TABLE_MIN = "mini-table-min.npy"         # fp16 per-row min [V, 1]
HEAD_NPZ = "mini-head-fp16.npz"          # pure-NumPy fp16 StructNet + BiGRU head
TOKENIZER = "tokenizer.json"
TOKENIZER_GZ = "tokenizer.json.gz"       # preferred; local dirs without it fall back to TOKENIZER
MANIFEST = "manifest.json"

MINI_FILES = {
    "table_q4": TABLE_Q4,
    "table_scale": TABLE_SCALE,
    "table_min": TABLE_MIN,
    "head_npz": HEAD_NPZ,
    "tokenizer": TOKENIZER_GZ,
    "manifest": MANIFEST,
}

# Pinned SHA-256 digests for REPO @ REVISION (verified by tools/stage_weights.py).
WEIGHTS_SHA256 = {
    MANIFEST: "22cbc67cbfa5707e7698cbd5674d9bc8790ab423a5ce68f567ace029ced50ed0",
    HEAD_NPZ: "fa5ad3c62c8dfb78632041e4928dcf72c276677dc27169f2476c97c6c5ab51e4",
    TABLE_MIN: "cbc324c3a6037d91b377ceba549fe1e6f42391dea2a4ec7265e3802a15dc4e31",
    TABLE_Q4: "abdc0fb74e8b6b871b4fe27db7f5dc789c3e059b3ac5ddca0d537f68e3131ee1",
    TABLE_SCALE: "fcd9391634bab29ad4e2681f457ecd84a9acf1c308b38276d695462b2171e840",
    TOKENIZER_GZ: "7634ca6c905728c571938fe7b0d48c2944c80df4a7cb2a6ca9652762158457cf",
}


def check_mode(mode):
    """Validate `mode`. Only 'mini' is supported; 'base' was removed in 0.6.0."""
    if mode == "mini":
        return mode
    if mode == "base":
        raise ValueError(
            "mode='base' was removed in htmlsift 0.6.0; base remains in htmlsift-research "
            "as the distillation teacher for mini"
        )
    raise ValueError(f"unknown mode {mode!r}; expected 'mini'")


@dataclass
class Manifest:
    """The per-model config that travels in the bundle (feats spec + z-score stats +
    sizes), read from manifest.json."""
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


def _tokenizer_path(base):
    """The bundle's gzipped tokenizer if present, else plain tokenizer.json."""
    gz = base / TOKENIZER_GZ
    return gz if gz.is_file() else base / TOKENIZER


def resolve_bundle(mode="mini", local_dir=None):
    """{logical name -> local file path} for the mini bundle. Reads from `local_dir` when
    given, otherwise from the weights bundled inside the installed package."""
    check_mode(mode)
    base = Path(local_dir) if local_dir is not None else WEIGHTS_DIR
    paths = {name: base / fn for name, fn in MINI_FILES.items() if name != "tokenizer"}
    paths["tokenizer"] = _tokenizer_path(base)
    if local_dir is None:
        missing = [p.name for p in paths.values() if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                f"bundled mini weights missing from {base} ({', '.join(missing)}); "
                "run 'python tools/stage_weights.py' in a git checkout or pass bundle_dir=..."
            )
    return paths
