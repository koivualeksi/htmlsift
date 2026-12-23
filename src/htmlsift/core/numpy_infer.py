"""Pure-NumPy forward for the 0.5.0+ mini model (int4-asym mmap table + StructNet + BiGRU).

Embed the page's distinct token ids through the memory-mapped int4-asym table, mean-pool
by block membership, encode structural features with StructNet, sweep the 1-layer BiGRU
over chunks of CHUNK blocks in lockstep (forward and backward simultaneously, carrying
hidden state across chunk edges), and sigmoid. NumPy only -- no onnxruntime and no torch.
"""
import ctypes
import sys
from itertools import chain

import numpy as np

from .prep_page import prep_page

POOL_CHUNK = 32768                # tokens gathered per pooling batch
CHUNK = 2048                      # blocks per chunk (bounds peak memory on whale pages)
TRIM_BLOCKS = 1000                # pages above this many blocks trim the heap after

_F32_ONE = np.float32(1.0)
_F32_EPS = np.float32(1e-5)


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


def _npy_table_q4(q4_path, scale_path, min_path):
    """Memory-mapped packed unsigned int4-asym (uint8 [V, r/2], fp16 scale [V, 1],
    fp16 min [V, 1]) -> ids -> emb [len(ids), r] float32."""
    q4 = np.load(q4_path, mmap_mode="r")
    scale = np.load(scale_path).astype(np.float32)
    vmin = np.load(min_path).astype(np.float32)

    def run(ids):
        p = q4.take(ids, 0)
        emb = np.empty((len(ids), p.shape[1] * 2), dtype=np.float32)
        emb[:, 0::2] = p & 0x0F
        emb[:, 1::2] = p >> 4
        emb *= scale.take(ids, 0)
        emb += vmin.take(ids, 0)
        return emb
    return run


def _pool_page(table_fn, page):
    """Per-block mean-pooled token embeddings [n, H]. Supports either a pre-tokenized
    page (`ids` + `members`) or a streaming mini page (`tok` + `blocks`), chunked in
    CHUNK slices so huge whale pages never materialize all token offsets at once."""
    if "ids" in page:
        uniq, inv = np.unique(page["ids"], return_inverse=True)
        return pool(table_fn(uniq.astype(np.int64)), inv, page["members"])
    tok, blocks, cap = page["tok"], page["blocks"], page.get("cap", 0)
    parts = []
    for s in range(0, len(blocks), CHUNK):
        sub = prep_page(tok, blocks[s:s + CHUNK], 0, cap=cap)
        uniq, inv = np.unique(sub["ids"], return_inverse=True)
        parts.append(pool(table_fn(uniq.astype(np.int64)), inv, sub["members"]))
    return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)


def _n_blocks(page):
    return len(page["members"]) if "members" in page else len(page["blocks"])


def _gelu(x):
    """Exact fp32 GELU via Abramowitz & Stegun 7.1.26 erf polynomial (max err 1.5e-7)."""
    z = x * np.float32(0.7071067811865475)
    az = np.abs(z)
    t = _F32_ONE / (_F32_ONE + np.float32(0.3275911) * az)
    poly = (
        ((((np.float32(1.061405429) * t + np.float32(-1.453152027)) * t
           + np.float32(1.421413741)) * t + np.float32(-0.284496736)) * t
         + np.float32(0.254829592)) * t
    )
    erf_z = np.copysign(_F32_ONE - poly * np.exp(-(az * az)), z)
    return np.float32(0.5) * x * (_F32_ONE + erf_z)


def load_struct_numpy(table_paths, head_npz_path, chunk=CHUNK):
    """Load a 0.5.0+ StructNet + BiGRU bundle (int4-asym mmap table + fp16 .npz head)
    -> infer_fn(page) -> per-block probs (np.float32). Pure NumPy, no onnxruntime."""
    table_fn = _npy_table_q4(*table_paths)
    with np.load(head_npz_path) as data:
        w = {k: np.ascontiguousarray(data[k], dtype=np.float32) for k in data.files}

    tag_w = w["struct.tag.weight"]
    cls_w = w["struct.cls.weight"]
    ln_w = w["struct.mlp.0.weight"]
    ln_b = w["struct.mlp.0.bias"]
    l1_w = np.ascontiguousarray(w["struct.mlp.1.weight"].T)
    l1_b = w["struct.mlp.1.bias"]
    l3_w = np.ascontiguousarray(w["struct.mlp.3.weight"].T)
    l3_b = w["struct.mlp.3.bias"]

    w_ih_f = np.ascontiguousarray(w["gru.weight_ih_l0"].T)
    w_ih_b = np.ascontiguousarray(w["gru.weight_ih_l0_reverse"].T)
    w_ih_fb = np.ascontiguousarray(np.concatenate([w_ih_f, w_ih_b], axis=1))
    w_hh_f = np.ascontiguousarray(w["gru.weight_hh_l0"].T)
    w_hh_b = np.ascontiguousarray(w["gru.weight_hh_l0_reverse"].T)
    b_ih_f = w["gru.bias_ih_l0"]
    b_hh_f = w["gru.bias_hh_l0"]
    b_ih_b = w["gru.bias_ih_l0_reverse"]
    b_hh_b = w["gru.bias_hh_l0_reverse"]

    hid = w_hh_f.shape[0]
    h2 = 2 * hid
    h3 = 3 * hid
    d_struct = l3_b.shape[0]
    d_in_struct = ln_w.shape[0]
    d_emb = tag_w.shape[1]
    out_w_f = np.ascontiguousarray(w["out.weight"][0, :hid])
    out_w_b = np.ascontiguousarray(w["out.weight"][0, hid:])
    out_b = np.float32(w["out.bias"][0])

    # Fold b_hh[:2*hid] into b_ih[:2*hid] (r, z gates); keep b_hh[2*hid:] for n gate.
    b_ih_f_fold = b_ih_f.copy()
    b_ih_f_fold[:h2] += b_hh_f[:h2]
    b_ih_b_fold = b_ih_b.copy()
    b_ih_b_fold[:h2] += b_hh_b[:h2]
    b_ih_fb_fold = np.ascontiguousarray(np.concatenate([b_ih_f_fold, b_ih_b_fold]))
    b_hh_fb_n = np.ascontiguousarray(np.stack([b_hh_f[h2:], b_hh_b[h2:]], axis=0))

    def _run_struct_slice(tags, cls, abc, num):
        c, p_len = tags.shape
        te = tag_w[tags]                                        # [c, P, E]
        ce = cls_w[cls].sum(axis=-2)                            # [c, P, E]
        cnt = (cls > 0).sum(axis=-1, keepdims=True)
        np.maximum(cnt, 1, out=cnt)
        ce /= cnt.astype(np.float32)
        z = np.empty((c, d_in_struct), dtype=np.float32)
        path_w = p_len * 2 * d_emb
        zv = z[:, :path_w].reshape(c, p_len, 2 * d_emb)
        zv[:, :, :d_emb] = te
        zv[:, :, d_emb:] = ce
        abc_end = path_w + abc.shape[1]
        z[:, path_w:abc_end] = abc
        z[:, abc_end:] = num
        mu = z.mean(axis=-1, keepdims=True)
        z -= mu
        var = (z * z).mean(axis=-1, keepdims=True)
        var += _F32_EPS
        np.sqrt(var, out=var)
        z /= var
        z *= ln_w
        z += ln_b
        h1 = z @ l1_w
        h1 += l1_b
        return _gelu(h1) @ l3_w + l3_b

    def _run_struct(st):
        n = len(st["tags"])
        if n <= chunk:
            return _run_struct_slice(st["tags"], st["cls"], st["abc"], st["num"])
        out = np.empty((n, d_struct), dtype=np.float32)
        for s in range(0, n, chunk):
            e = s + chunk
            out[s:e] = _run_struct_slice(
                st["tags"][s:e], st["cls"][s:e], st["abc"][s:e], st["num"][s:e]
            )
        return out

    def forward(page):
        tvec = _pool_page(table_fn, page)
        svec = _run_struct(page["struct"])
        x = np.concatenate([tvec, svec], axis=-1)
        n = x.shape[0]

        # Lockstep BiGRU: advance forward [s:e] and backward [n-e:n-s][::-1] chunks
        # together in one [2, ...] loop, halving Python loop iterations and ufunc calls.
        h = np.zeros((2, hid), dtype=np.float32)
        gh = np.empty((2, h3), dtype=np.float32)
        rz_buf = np.empty((2, h2), dtype=np.float32)
        n_buf = np.empty((2, hid), dtype=np.float32)
        gh_rz, gh_n = gh[:, :h2], gh[:, h2:]
        r_buf, z_buf = rz_buf[:, :hid], rz_buf[:, hid:]
        gh0, gh1 = gh[0], gh[1]

        lf = np.empty(n, dtype=np.float32)
        lb = np.empty(n, dtype=np.float32)
        m_max = min(n, chunk)
        H_buf = np.empty((m_max, 2, hid), dtype=np.float32)
        gi_pair = np.empty((m_max, 2, h3), dtype=np.float32)

        dot, add, sub, mul, neg, exp, recip, tanh = (
            np.dot, np.add, np.subtract, np.multiply,
            np.negative, np.exp, np.reciprocal, np.tanh,
        )
        one = _F32_ONE

        with np.errstate(over="ignore"):
            for s in range(0, n, chunk):
                e = min(s + chunk, n)
                m = e - s
                bs, be = n - e, n - s
                gp = gi_pair[:m]
                if n <= chunk:
                    gfb = x @ w_ih_fb
                    gfb += b_ih_fb_fold
                    gp[:, 0, :] = gfb[:, :h3]
                    gp[:, 1, :] = gfb[::-1, h3:]
                else:
                    gp[:, 0, :] = x[s:e] @ w_ih_f
                    gp[:, 0, :] += b_ih_f_fold
                    gp[:, 1, :] = (x[bs:be] @ w_ih_b)[::-1]
                    gp[:, 1, :] += b_ih_b_fold
                gi_rz = gp[:, :, :h2]
                gi_n = gp[:, :, h2:]

                Hc = H_buf[:m]
                for gi_rz_t, gi_n_t, cur in zip(gi_rz, gi_n, Hc, strict=True):
                    dot(h[0], w_hh_f, out=gh0)
                    dot(h[1], w_hh_b, out=gh1)
                    add(gi_rz_t, gh_rz, out=rz_buf)
                    neg(rz_buf, out=rz_buf)
                    exp(rz_buf, out=rz_buf)
                    add(rz_buf, one, out=rz_buf)
                    recip(rz_buf, out=rz_buf)

                    add(gh_n, b_hh_fb_n, out=n_buf)
                    mul(r_buf, n_buf, out=n_buf)
                    add(n_buf, gi_n_t, out=n_buf)
                    tanh(n_buf, out=n_buf)

                    sub(h, n_buf, out=cur)
                    mul(cur, z_buf, out=cur)
                    add(cur, n_buf, out=cur)
                    h = cur
                lf[s:e] = Hc[:, 0, :] @ out_w_f
                lb[bs:be] = (Hc[:, 1, :] @ out_w_b)[::-1]

            logits = lf + lb + out_b
            neg(logits, out=logits)
            exp(logits, out=logits)
            logits += one
            recip(logits, out=logits)
        return logits

    def infer_fn(page):
        probs = forward(page)
        if _n_blocks(page) > TRIM_BLOCKS:
            trim_heap()
        return probs
    return infer_fn
