"""Torch-free onnxruntime forward for the mini model (int8 table + BiGRU head).

Embed the page's distinct token ids through the int8 table graph, mean-pool by block
membership, concat any structural features, run the head graph, sigmoid. numpy +
onnxruntime only -- no torch. The table is a per-id lookup, so embedding each distinct id
once gives the same rows as embedding every token, and memory scales with the page's
vocabulary instead of its length.
"""
import ctypes
import sys
from itertools import chain

import numpy as np
import onnxruntime as ort

POOL_CHUNK = 32768                # tokens gathered per pooling batch
TRIM_BLOCKS = 1000                # pages above this many blocks trim the heap after


def _find_malloc_trim():
    """glibc's malloc_trim, or None off Linux or on a libc without it (e.g. musl)."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        return ctypes.CDLL("libc.so.6").malloc_trim
    except (OSError, AttributeError):
        return None


_MALLOC_TRIM = _find_malloc_trim()


def trim_heap():
    """Return freed heap memory to the OS (glibc malloc_trim). No-op elsewhere."""
    if _MALLOC_TRIM is not None:
        _MALLOC_TRIM(0)


def pool(emb_u, inv, members):
    """Per-block mean of the member tokens' embeddings -> [n, H]. emb_u holds one row
    per distinct id and emb_u[inv[t]] is token t's. A token-less block pools to zeros."""
    lengths = np.fromiter(map(len, members), np.int64, len(members))
    flat = inv[np.fromiter(chain.from_iterable(members), np.int64, int(lengths.sum()))]
    ends = np.cumsum(lengths)
    pooled = np.zeros((len(members), emb_u.shape[1]), dtype=np.float32)
    lo = 0
    while lo < len(members):
        hi = max(int(np.searchsorted(ends, ends[lo] - lengths[lo] + POOL_CHUNK, "right")), lo + 1)
        nz = np.flatnonzero(lengths[lo:hi]) + lo
        if nz.size:
            starts = ends[nz] - lengths[nz]
            rows = emb_u[flat[starts[0]:ends[nz[-1]]]]
            sums = np.add.reduceat(rows, starts - starts[0], axis=0)
            pooled[nz] = sums / lengths[nz, None].astype(np.float32)
        lo = hi
    return pooled


def load_mini(table_path, head_path, threads=None):
    """The two mini graphs -> infer_fn(page) -> per-block probs (np.float32): the
    (page -> probs) contract the extractor consumes. The arena and memory pattern are
    off so a page's tensors are freed after its run instead of held at peak."""
    opts = ort.SessionOptions()
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    if threads:
        opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
    table = ort.InferenceSession(str(table_path), opts, providers=["CPUExecutionProvider"])
    head = ort.InferenceSession(str(head_path), opts, providers=["CPUExecutionProvider"])

    def forward(page):
        uniq, inv = np.unique(page["ids"], return_inverse=True)
        emb_u = table.run(["out"], {"ids": uniq.astype(np.int64)})[0]          # [U, H]
        x = pool(emb_u, inv, page["members"])                                  # [n, H]
        if page.get("feats") is not None:
            x = np.concatenate([x, page["feats"].astype(np.float32)], 1)       # [n, H+K]
        logits = head.run(["logits"], {"x": x[None]})[0][0]                    # [n]
        return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)

    def infer_fn(page):
        probs = forward(page)
        if len(page["members"]) > TRIM_BLOCKS:
            trim_heap()
        return probs
    return infer_fn
