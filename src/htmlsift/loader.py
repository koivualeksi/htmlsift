"""Assemble the mini bundle into a ready-to-run Model: resolve the weights directory,
read its manifest, build the tokenizer and pure-NumPy inference forward, and package
the structural feature config.
"""
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ._artifacts import Manifest, check_mode, resolve_bundle
from .core.features import _zscore_idx, apply_zscore
from .core.numpy_infer import load_struct_numpy, trim_heap
from .core.struct_features import collect_struct
from .core.tokenizer import FastTokenizer


@dataclass
class Model:
    """Everything one extract() needs, already loaded. Held by the Extractor so a
    process loads the model once and reuses it."""
    mode: str
    tok: Callable                 # prep_page-compatible tokenizer
    infer_fn: Callable            # page -> per-block probs (np.float32)
    feats: str | None             # feature group, e.g. "ABC"
    zscore: tuple | None          # (idx, mean, std) for apply_zscore
    cap: int
    window: int
    arch: str = "struct"
    strip_md: bool = False

    def struct_features(self, lines, line_src):
        """Single-pass structure features dict aligned with non-empty rendered blocks."""
        abc, num, tags, cls = collect_struct(lines, line_src)
        if self.zscore is not None:
            abc = apply_zscore(abc, self.zscore)
        return {"abc": abc, "num": num, "tags": tags, "cls": cls}


def load_model(mode="mini", bundle_dir=None):
    """Load the pure-NumPy mini model into a Model. `bundle_dir` reads a local bundle
    (development); otherwise the weights bundled inside the installed package are used."""
    check_mode(mode)
    paths = resolve_bundle(mode, local_dir=bundle_dir)
    manifest = Manifest.from_file(paths["manifest"])
    if manifest.feats != "ABC":
        raise ValueError(
            f"struct bundle requires manifest.feats == 'ABC', got {manifest.feats!r}"
        )
    tok = FastTokenizer.from_file(paths["tokenizer"])
    infer_fn = load_struct_numpy(
        (paths["table_q4"], paths["table_scale"], paths["table_min"]),
        paths["head_npz"],
    )
    trim_heap()
    return Model(mode=mode, tok=tok, infer_fn=infer_fn, feats=manifest.feats,
                 zscore=_zscore_from_manifest(manifest), cap=manifest.cap,
                 window=manifest.window, arch=manifest.arch or "struct",
                 strip_md=manifest.strip_md)


def _zscore_from_manifest(m):
    """(idx, mean, std) for apply_zscore, or None. idx comes from the feats layout;
    the bundle's mean/std must be ordered to match it (ZSCORE_COLS in group order:
    depth, log_chars)."""
    if not m.feats:
        return None
    idx = _zscore_idx(m.feats)
    if not idx:
        return None
    mean = np.asarray(m.zscore_mean, dtype=np.float32)
    std = np.asarray(m.zscore_std, dtype=np.float32)
    if not (len(idx) == mean.size == std.size):
        raise ValueError(
            f"manifest z-score length mismatch: idx {len(idx)}, mean {mean.size}, std {std.size}")
    return (idx, mean, std)
