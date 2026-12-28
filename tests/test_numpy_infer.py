"""Tests for the pure-NumPy StructNet + BiGRU inference path (zero onnxruntime, zero HF hub)."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from htmlsift._artifacts import HEAD_NPZ, MINI_FILES, TABLE_Q4, WEIGHTS_DIR, resolve_bundle
from htmlsift.core import numpy_infer
from htmlsift.core.numpy_infer import (
    CHUNK,
    TRIM_BLOCKS,
    _npy_table_q4,
    _pool_page,
    load_struct_numpy,
    pool,
    trim_heap,
)

DATA = Path(__file__).parent / "data"
BUNDLE = os.environ.get("HTMLSIFT_BUNDLE")


def _full_pool(emb, members):
    """Reference pooling: every token embedded, then a per-block mean."""
    out = np.zeros((len(members), emb.shape[1]), dtype=np.float32)
    for i, mem in enumerate(members):
        if mem:
            out[i] = emb[mem].mean(0)
    return out


def test_dedup_pool_matches_full_pool():
    rng = np.random.default_rng(0)
    table = rng.standard_normal((500, 16)).astype(np.float32)
    ids = rng.integers(0, 50, size=3000).astype(np.int64)        # heavy repetition
    members = [[], [0, 1, 2], [2, 3], list(range(4, 2500)), [], list(range(2500, 3000))]
    uniq, inv = np.unique(ids, return_inverse=True)
    np.testing.assert_allclose(pool(table[uniq], inv, members), _full_pool(table[ids], members),
                               rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("members", [
    [[], [0, 1], [], [], [2, 3, 4], []],      # empty first, last and consecutive blocks
    [[0, 1, 2], [2, 3], [3, 4]],              # tokens shared by adjacent blocks
    [[], [], []],                             # no block has tokens
    [],                                       # no blocks
])
def test_pool_edge_cases(members):
    emb = np.random.default_rng(1).standard_normal((5, 8)).astype(np.float32)
    out = pool(emb, np.arange(5), members)
    assert out.shape == (len(members), 8) and out.dtype == np.float32
    np.testing.assert_allclose(out, _full_pool(emb, members), rtol=1e-6, atol=1e-6)


def test_pool_batches_match_unbatched(monkeypatch):
    monkeypatch.setattr(numpy_infer, "POOL_CHUNK", 7)
    emb = np.random.default_rng(2).standard_normal((100, 8)).astype(np.float32)
    members = [[0, 1, 2], [], [3, 4, 5, 6], list(range(7, 30)), [], [30, 31], [31, 32],
               list(range(33, 100)), []]
    np.testing.assert_allclose(pool(emb, np.arange(100), members), _full_pool(emb, members),
                               rtol=1e-6, atol=1e-6)


def test_npy_table_q4_unpacks_exact_and_mmaps(monkeypatch, tmp_path):
    rng = np.random.default_rng(7)
    q4 = rng.integers(0, 16, size=(20, 8), dtype=np.uint8)
    packed = q4[:, 0::2] | (q4[:, 1::2] << 4)
    scale = rng.uniform(0.01, 0.2, size=(20, 1)).astype(np.float16)
    vmin = rng.uniform(-1.0, 0.0, size=(20, 1)).astype(np.float16)
    np.save(tmp_path / "q4.npy", packed)
    np.save(tmp_path / "s.npy", scale)
    np.save(tmp_path / "m.npy", vmin)
    modes = []
    real_load = np.load

    def spy_load(path, mmap_mode=None):
        modes.append(mmap_mode)
        return real_load(path, mmap_mode=mmap_mode)

    monkeypatch.setattr(numpy_infer.np, "load", spy_load)
    ids = np.array([3, 0, 19, 3], dtype=np.int64)
    emb = _npy_table_q4(tmp_path / "q4.npy", tmp_path / "s.npy", tmp_path / "m.npy")(ids)
    assert modes[0] == "r"
    ref = q4[ids].astype(np.float32) * scale[ids].astype(np.float32) + vmin[ids].astype(np.float32)
    assert emb.dtype == np.float32 and emb.shape == (4, 8)
    np.testing.assert_array_equal(emb, ref)


def test_chunked_pool_page_matches_full_prep_page(monkeypatch):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    from htmlsift.core.prep_page import prep_page
    from htmlsift.core.tokenizer import FastTokenizer

    vocab = {w: i for i, w in enumerate(["[UNK]", "alpha", "beta", "gamma", "delta"])}
    tk = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = Whitespace()
    tok = FastTokenizer(tk)
    table = np.random.default_rng(9).standard_normal((len(vocab), 6)).astype(np.float32)
    blocks = ["alpha beta", "gamma", "delta alpha gamma", "beta", "alpha", "gamma delta", "beta"]

    full = prep_page(tok, blocks, 8192, cap=0)
    ref = _pool_page(lambda ids: table[ids], full)

    monkeypatch.setattr(numpy_infer, "CHUNK", 3)
    got = _pool_page(lambda ids: table[ids], {"tok": tok, "blocks": blocks, "cap": 0})
    np.testing.assert_array_equal(got, ref)


def test_trim_heap_noop_without_malloc_trim(monkeypatch):
    monkeypatch.setattr(numpy_infer, "_MALLOC_TRIM", None)
    trim_heap()


def test_trim_heap_on_this_platform():
    assert (numpy_infer._MALLOC_TRIM is None) == (not numpy_infer.sys.platform.startswith("linux"))
    trim_heap()


def _make_dummy_bundle(tmp_path, vocab=64, rank=8, hidden=16, d_struct=12, seed=0):
    rng = np.random.default_rng(seed)
    q4 = rng.integers(0, 256, size=(vocab, rank // 2), dtype=np.uint8)
    scale = rng.uniform(0.01, 0.1, size=(vocab, 1)).astype(np.float16)
    vmin = rng.uniform(-0.5, 0.0, size=(vocab, 1)).astype(np.float16)
    q4_p = tmp_path / "mini-table-q4.npy"
    sc_p = tmp_path / "mini-table-scale.npy"
    mn_p = tmp_path / "mini-table-min.npy"
    np.save(q4_p, q4)
    np.save(sc_p, scale)
    np.save(mn_p, vmin)

    d_in = 6 * 2 * 16 + 33 + 33
    d_gru_in = rank + d_struct
    st = {
        "struct.tag.weight": rng.standard_normal((85, 16)).astype(np.float16),
        "struct.cls.weight": rng.standard_normal((2048, 16)).astype(np.float16),
        "struct.mlp.0.weight": np.ones(d_in, dtype=np.float16),
        "struct.mlp.0.bias": np.zeros(d_in, dtype=np.float16),
        "struct.mlp.1.weight": (rng.standard_normal((128, d_in)) * 0.05).astype(np.float16),
        "struct.mlp.1.bias": np.zeros(128, dtype=np.float16),
        "struct.mlp.3.weight": (rng.standard_normal((d_struct, 128)) * 0.05).astype(np.float16),
        "struct.mlp.3.bias": np.zeros(d_struct, dtype=np.float16),
        "gru.weight_ih_l0": (rng.standard_normal((3 * hidden, d_gru_in)) * 0.1).astype(np.float16),
        "gru.weight_hh_l0": (rng.standard_normal((3 * hidden, hidden)) * 0.1).astype(np.float16),
        "gru.bias_ih_l0": np.zeros(3 * hidden, dtype=np.float16),
        "gru.bias_hh_l0": np.zeros(3 * hidden, dtype=np.float16),
        "gru.weight_ih_l0_reverse": (
            rng.standard_normal((3 * hidden, d_gru_in)) * 0.1
        ).astype(np.float16),
        "gru.weight_hh_l0_reverse": (
            rng.standard_normal((3 * hidden, hidden)) * 0.1
        ).astype(np.float16),
        "gru.bias_ih_l0_reverse": np.zeros(3 * hidden, dtype=np.float16),
        "gru.bias_hh_l0_reverse": np.zeros(3 * hidden, dtype=np.float16),
        "out.weight": (rng.standard_normal((1, 2 * hidden)) * 0.1).astype(np.float16),
        "out.bias": np.zeros(1, dtype=np.float16),
    }
    npz_p = tmp_path / HEAD_NPZ
    np.savez_compressed(npz_p, **st)
    return (q4_p, sc_p, mn_p), npz_p


def _dummy_page(rng, nb, nt=120, vocab=64):
    ids = rng.integers(0, vocab, nt, dtype=np.int64)
    members = [[] for _ in range(nb)]
    for t in range(nt):
        members[int(rng.integers(nb))].append(t)
    return {
        "ids": ids,
        "members": members,
        "struct": {
            "tags": rng.integers(0, 85, (nb, 6), dtype=np.int64),
            "cls": rng.integers(0, 2048, (nb, 6, 4), dtype=np.int64),
            "abc": rng.standard_normal((nb, 33)).astype(np.float32),
            "num": rng.standard_normal((nb, 33)).astype(np.float32),
        },
    }


def test_numpy_struct_chunk_invariance(tmp_path):
    """Chunking StructNet + BiGRU at chunk=7 reproduces unchunked chunk=2048 bit-closely."""
    table_p, npz_p = _make_dummy_bundle(tmp_path)
    page = _dummy_page(np.random.default_rng(1), nb=35)
    p_full = load_struct_numpy(table_p, npz_p, chunk=2048)(page)
    p_chunked = load_struct_numpy(table_p, npz_p, chunk=7)(page)
    assert p_full.shape == (35,)
    assert p_full.dtype == np.float32
    assert np.all((p_full >= 0.0) & (p_full <= 1.0))
    assert float(np.max(np.abs(p_full - p_chunked))) < 1e-6


@pytest.mark.parametrize("n_blocks, n_trims", [(1, 0), (TRIM_BLOCKS, 0), (TRIM_BLOCKS + 1, 1)])
def test_only_big_pages_trim_heap(monkeypatch, tmp_path, n_blocks, n_trims):
    calls = []
    monkeypatch.setattr(numpy_infer, "_MALLOC_TRIM", calls.append)
    table_p, npz_p = _make_dummy_bundle(tmp_path)
    infer = load_struct_numpy(table_p, npz_p)
    infer(_dummy_page(np.random.default_rng(2), nb=n_blocks, nt=max(n_blocks, 1)))
    assert len(calls) == n_trims


def test_real_struct_chunk_parity(monkeypatch):
    from htmlsift import Extractor

    bundle = BUNDLE or (str(WEIGHTS_DIR) if (WEIGHTS_DIR / "manifest.json").is_file() else None)
    if not bundle:
        pytest.skip("stage weights with tools/stage_weights.py or set HTMLSIFT_BUNDLE")
    html = (DATA / "sample.html").read_text(encoding="utf-8")
    ex = Extractor(bundle_dir=bundle)
    monkeypatch.setattr(numpy_infer, "CHUNK", CHUNK)
    blocks, ref = ex.extract(html, with_blocks=True)
    assert len(blocks) > 3 * 4
    monkeypatch.setattr(numpy_infer, "CHUNK", 4)
    blocks_c, probs_c = ex.extract(html, with_blocks=True)
    assert blocks_c == blocks
    np.testing.assert_allclose(probs_c, ref, atol=1e-5)
    assert int(((probs_c > 0.5) != (ref > 0.5)).sum()) == 0


def test_resolve_bundle_local_dir_keys(tmp_path):
    (tmp_path / TABLE_Q4).write_bytes(b"")
    (tmp_path / HEAD_NPZ).write_bytes(b"")
    paths = resolve_bundle("mini", local_dir=tmp_path)
    assert set(paths.keys()) == set(MINI_FILES.keys())
    assert paths["head_npz"] == tmp_path / HEAD_NPZ


def test_numpy_infer_never_imports_onnxruntime_or_hf():
    """Importing htmlsift + numpy_infer never loads onnxruntime or huggingface_hub."""
    code = (
        "import sys; import htmlsift; from htmlsift.core import numpy_infer; "
        "assert 'onnxruntime' not in sys.modules, 'onnxruntime was imported!'; "
        "assert 'huggingface_hub' not in sys.modules, 'huggingface_hub was imported!'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
