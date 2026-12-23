"""Tests for the pure-NumPy 0.5.0+ StructNet + BiGRU inference path (zero onnxruntime)."""
import subprocess
import sys

import numpy as np

from htmlsift._artifacts import HEAD_NPZ, MINI_FILES_STRUCT_NP, TABLE_Q4, resolve_bundle
from htmlsift.core.numpy_infer import load_struct_numpy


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


def test_numpy_struct_chunk_invariance(tmp_path):
    """Chunking StructNet + BiGRU at chunk=7 reproduces unchunked chunk=2048 bit-closely."""
    table_p, npz_p = _make_dummy_bundle(tmp_path)
    rng = np.random.default_rng(1)
    nb, nt = 35, 120
    ids = rng.integers(0, 64, nt, dtype=np.int64)
    members = [[] for _ in range(nb)]
    for t in range(nt):
        members[int(rng.integers(nb))].append(t)
    page = {
        "ids": ids,
        "members": members,
        "struct": {
            "tags": rng.integers(0, 85, (nb, 6), dtype=np.int64),
            "cls": rng.integers(0, 2048, (nb, 6, 4), dtype=np.int64),
            "abc": rng.standard_normal((nb, 33)).astype(np.float32),
            "num": rng.standard_normal((nb, 33)).astype(np.float32),
        },
    }
    p_full = load_struct_numpy(table_p, npz_p, chunk=2048)(page)
    p_chunked = load_struct_numpy(table_p, npz_p, chunk=7)(page)
    assert p_full.shape == (nb,)
    assert p_full.dtype == np.float32
    assert np.all((p_full >= 0.0) & (p_full <= 1.0))
    assert float(np.max(np.abs(p_full - p_chunked))) < 1e-6


def test_resolve_bundle_detects_struct_numpy(tmp_path):
    """local_dir with mini-table-q4.npy + mini-head-fp16.npz selects MINI_FILES_STRUCT_NP."""
    (tmp_path / TABLE_Q4).write_bytes(b"")
    (tmp_path / HEAD_NPZ).write_bytes(b"")
    paths = resolve_bundle("mini", local_dir=tmp_path)
    assert set(paths.keys()) == set(MINI_FILES_STRUCT_NP.keys())
    assert paths["head_npz"] == tmp_path / HEAD_NPZ


def test_numpy_infer_never_imports_onnxruntime():
    """Importing htmlsift + numpy_infer never loads onnxruntime."""
    code = (
        "import sys; import htmlsift; from htmlsift.core import numpy_infer; "
        "assert 'onnxruntime' not in sys.modules, 'onnxruntime was imported!'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
