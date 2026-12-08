"""Torch-free onnxruntime forward for the mini model (int8 table + BiGRU head).

Embed the page's distinct token ids through the int8 table, mean-pool by block
membership, concat any structural features, run the head, sigmoid. numpy +
onnxruntime only -- no torch. The table is a per-id lookup, so embedding each distinct id
once gives the same rows as embedding every token, and memory scales with the page's
vocabulary instead of its length.

From 0.4.0 the table is a memory-mapped .npy pair and the head is split into its two
directions, run over the page in chunks of CHUNK blocks, so head memory follows CHUNK
instead of page length. Earlier bundles carry one table graph and one head graph.
"""
import ctypes
import sys
from itertools import chain

import numpy as np
import onnxruntime as ort

POOL_CHUNK = 32768                # tokens gathered per pooling batch
CHUNK = 2048                      # blocks per split-head call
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


def _npy_table(q_path, scale_path):
    """The memory-mapped (int8 [V, r], fp32 scale [V, 1]) pair -> ids -> emb [len(ids), r].
    Same ops as the table graph (gather, cast, * scale), so the rows are bit-identical;
    the table's pages stay file-backed instead of private heap."""
    q = np.load(q_path, mmap_mode="r")
    scale = np.load(scale_path, mmap_mode="r")

    def run(ids):
        emb = q.take(ids, 0).astype(np.float32)
        emb *= scale.take(ids, 0)                   # in place: one fp32 buffer at peak
        return emb
    return run


def _split_head(fwd, bwd):
    """The two stateful head graphs -> x [n, d_in] -> logits [n]. logits = W_f h_f +
    W_b h_b + b, so fwd sweeps the chunks left to right writing its term and bwd sweeps
    right to left adding its own, each carrying its GRU state across chunk edges: exact,
    not windowed."""
    hid = {i.name: i for i in fwd.get_inputs()}["h_in"].shape[2]

    def run(x):
        starts = range(0, len(x), CHUNK)
        logits = np.zeros(len(x), dtype=np.float32)
        for sess, order in ((fwd, starts), (bwd, reversed(starts))):
            h = np.zeros((1, 1, hid), dtype=np.float32)
            for s in order:
                part, h = sess.run(["logits", "h_out"], {"x": x[None, s:s + CHUNK], "h_in": h})
                logits[s:s + CHUNK] += part[0]
        return logits
    return run


def load_mini(table_path, head_path, threads=None):
    """The mini bundle -> infer_fn(page) -> per-block probs (np.float32): the
    (page -> probs) contract the extractor consumes. table_path is the (int8, scale)
    .npy pair, or the table graph before 0.4.0; head_path is the (fwd, bwd) pair, or the
    single head graph. The arena and memory pattern are off so a page's tensors are
    freed after its run instead of held at peak."""
    opts = ort.SessionOptions()
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    if threads:
        opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1

    def session(path):
        return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    if isinstance(table_path, tuple):
        table_fn = _npy_table(*table_path)
    else:
        table = session(table_path)

        def table_fn(ids):
            return table.run(["out"], {"ids": ids})[0]
    if isinstance(head_path, tuple):
        head_fn = _split_head(*map(session, head_path))
    else:
        head = session(head_path)

        def head_fn(x):
            return head.run(["logits"], {"x": x[None]})[0][0]

    def forward(page):
        uniq, inv = np.unique(page["ids"], return_inverse=True)
        emb_u = table_fn(uniq.astype(np.int64))                                # [U, H]
        x = pool(emb_u, inv, page["members"])                                  # [n, H]
        if page.get("feats") is not None:
            x = np.concatenate([x, page["feats"].astype(np.float32)], 1)       # [n, H+K]
        logits = head_fn(x)                                                    # [n]
        return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)

    def infer_fn(page):
        probs = forward(page)
        if len(page["members"]) > TRIM_BLOCKS:
            trim_heap()
        return probs
    return infer_fn
