"""The mini forward: embedding distinct ids once must pool to exactly what embedding every
token did, the .npy table matches the dequantized rows, the chunked split head matches one
unchunked pass, sessions run without the arena, and only big pages trim the heap. The
real-model check needs a local bundle (HTMLSIFT_BUNDLE)."""
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnxruntime")

from htmlsift.core import onnx_infer  # noqa: E402
from htmlsift.core.onnx_infer import (  # noqa: E402
    CHUNK,
    TRIM_BLOCKS,
    _npy_table,
    _npy_table_q4,
    _pool_page,
    _split_head,
    load_mini,
    pool,
    trim_heap,
)

DATA = Path(__file__).parent / "data"
BUNDLE = os.environ.get("HTMLSIFT_BUNDLE")


def _full_pool(emb, members):
    """The pre-dedup pooling: every token embedded, then a per-block mean."""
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
    monkeypatch.setattr(onnx_infer, "POOL_CHUNK", 7)
    emb = np.random.default_rng(2).standard_normal((100, 8)).astype(np.float32)
    members = [[0, 1, 2], [], [3, 4, 5, 6], list(range(7, 30)), [], [30, 31], [31, 32],
               list(range(33, 100)), []]
    np.testing.assert_allclose(pool(emb, np.arange(100), members), _full_pool(emb, members),
                               rtol=1e-6, atol=1e-6)


class _FakeSession:
    """Records its session options and each run's feed and run options; returns zeros
    of the right shape."""
    opts = []
    runs = []

    def __init__(self, path, sess_options=None, *a, **k):
        self.kind = "table" if "table" in path else "head"
        _FakeSession.opts.append(sess_options)

    def run(self, names, feed, run_options=None):
        _FakeSession.runs.append((self.kind, feed, run_options))
        if self.kind == "table":
            return [np.zeros((len(feed["ids"]), 4), dtype=np.float32)]
        return [np.zeros((1, feed["x"].shape[1]), dtype=np.float32)]


@pytest.fixture
def trims(monkeypatch):
    """Counts heap trims instead of calling malloc_trim."""
    calls = []
    monkeypatch.setattr(onnx_infer, "_MALLOC_TRIM", calls.append)
    return calls


@pytest.fixture
def fake_infer(monkeypatch, trims):
    monkeypatch.setattr(onnx_infer.ort, "InferenceSession", _FakeSession)
    _FakeSession.opts, _FakeSession.runs = [], []
    return load_mini("table.onnx", "head.onnx")


def _page(ids, n_blocks):
    ids = np.asarray(ids, dtype=np.int64)
    return {"ids": ids, "members": [[0]] * n_blocks, "feats": None}


def test_table_runs_once_on_distinct_ids(fake_infer):
    fake_infer(_page([7, 3, 7, 7, 3, 9], 2))
    (kind, feed, _), _ = _FakeSession.runs
    assert kind == "table" and feed["ids"].tolist() == [3, 7, 9]
    assert feed["ids"].dtype == np.int64


def test_sessions_run_without_arena(fake_infer):
    fake_infer(_page([0], 2))
    assert len(_FakeSession.opts) == 2
    for opts in _FakeSession.opts:
        assert opts.enable_cpu_mem_arena is False and opts.enable_mem_pattern is False
        assert opts.intra_op_num_threads == 1 and opts.inter_op_num_threads == 1
        assert opts.get_session_config_entry("session.intra_op.allow_spinning") == "0"
    assert [ro for _, _, ro in _FakeSession.runs] == [None, None]


@pytest.mark.parametrize("n_blocks, n_trims", [(1, 0), (TRIM_BLOCKS, 0), (TRIM_BLOCKS + 1, 1)])
def test_only_big_pages_trim_heap(fake_infer, trims, n_blocks, n_trims):
    fake_infer(_page([0], n_blocks))
    assert len(trims) == n_trims


def test_trim_heap_noop_without_malloc_trim(monkeypatch):
    monkeypatch.setattr(onnx_infer, "_MALLOC_TRIM", None)
    trim_heap()


def test_trim_heap_on_this_platform():
    assert (onnx_infer._MALLOC_TRIM is None) == (not onnx_infer.sys.platform.startswith("linux"))
    trim_heap()


def test_npy_table_matches_dequantized_rows(monkeypatch, tmp_path):
    rng = np.random.default_rng(3)
    q = rng.integers(-128, 128, size=(50, 4), dtype=np.int8)
    scale = rng.random((50, 1), dtype=np.float32)
    np.save(tmp_path / "q.npy", q)
    np.save(tmp_path / "s.npy", scale)
    modes = []
    real_load = np.load

    def spy_load(path, mmap_mode=None):
        modes.append(mmap_mode)
        return real_load(path, mmap_mode=mmap_mode)
    monkeypatch.setattr(onnx_infer.np, "load", spy_load)
    ids = np.array([7, 0, 49, 7], dtype=np.int64)
    emb = _npy_table(tmp_path / "q.npy", tmp_path / "s.npy")(ids)
    assert modes == ["r", "r"]
    assert emb.dtype == np.float32 and emb.shape == (4, 4)
    np.testing.assert_array_equal(emb, q[ids].astype(np.float32) * scale[ids])


class _Input:
    def __init__(self, name, shape):
        self.name, self.shape = name, shape


class _FakeGRU:
    """A stateful one-direction head: a small nonlinear recurrence over the chunk's blocks,
    in time order for fwd and reversed for bwd, carrying h_in -> h_out like the split
    graphs. bwd outputs logits in time order and h_out at the chunk's first block."""
    HID = 3

    def __init__(self, path, sess_options=None, *a, **k):
        self.bwd = "bwd" in str(path)
        _FakeSession.opts.append(sess_options)

    def get_inputs(self):
        return [_Input("x", [1, "c", 2]), _Input("h_in", [1, 1, self.HID])]

    def run(self, names, feed, run_options=None):
        assert names == ["logits", "h_out"]
        x, h = feed["x"][0], feed["h_in"][0, 0].copy()
        out = np.zeros(len(x), dtype=np.float32)
        w = np.arange(1, self.HID + 1, dtype=np.float32) / self.HID
        for t in (reversed(range(len(x))) if self.bwd else range(len(x))):
            h = np.tanh(0.5 * h + x[t].sum() * w).astype(np.float32)
            out[t] = h.sum() + (0.25 if self.bwd else 0.0)
        return [out[None], h[None, None]]


def _fake_session(path, sess_options=None, *a, **k):
    cls = _FakeGRU if ("fwd" in path or "bwd" in path) else _FakeSession
    return cls(path, sess_options)


@pytest.mark.parametrize("n", [0, 1, 7, 14, 20])
@pytest.mark.parametrize("chunk", [1, 3, 7])
def test_split_head_chunks_match_one_pass(monkeypatch, n, chunk):
    x = np.random.default_rng(4).standard_normal((n, 2)).astype(np.float32)
    head = _split_head(_FakeGRU("fwd"), _FakeGRU("bwd"))
    monkeypatch.setattr(onnx_infer, "CHUNK", max(n, 1))
    ref = head(x)
    monkeypatch.setattr(onnx_infer, "CHUNK", chunk)
    np.testing.assert_allclose(head(x), ref, rtol=1e-6, atol=1e-6)
    assert ref.shape == (n,) and ref.dtype == np.float32


def test_split_head_carries_state(monkeypatch):
    """Restarting the state at a chunk edge changes the logits, so the parity test above
    would catch a dropped carry."""
    x = np.ones((6, 2), dtype=np.float32)
    head = _split_head(_FakeGRU("fwd"), _FakeGRU("bwd"))
    monkeypatch.setattr(onnx_infer, "CHUNK", 6)
    one = head(x)
    fresh = np.concatenate([head(x[:3]), head(x[3:])])
    assert not np.allclose(one, fresh)


def test_load_mini_npy_and_split_head(monkeypatch, tmp_path, trims):
    monkeypatch.setattr(onnx_infer.ort, "InferenceSession", _fake_session)
    _FakeSession.opts, _FakeSession.runs = [], []
    np.save(tmp_path / "q.npy", np.ones((10, 4), dtype=np.int8))
    np.save(tmp_path / "s.npy", np.full((10, 1), 0.5, dtype=np.float32))
    infer = load_mini((tmp_path / "q.npy", tmp_path / "s.npy"),
                      (tmp_path / "head-fwd.onnx", tmp_path / "head-bwd.onnx"))
    probs = infer(_page([1, 2, 3], TRIM_BLOCKS + 1))
    assert probs.shape == (TRIM_BLOCKS + 1,) and probs.dtype == np.float32
    assert len(_FakeSession.opts) == 2 and _FakeSession.runs == []      # no table session
    for opts in _FakeSession.opts:
        assert opts.enable_cpu_mem_arena is False and opts.enable_mem_pattern is False
    assert len(trims) == 1


def _reference_probs(page):
    """Probs straight from the bundle files: every token embedded (no dedup), a plain
    per-block mean, and the head over the whole page in one call."""
    import onnxruntime as ort

    from htmlsift._artifacts import HEAD, HEAD_BWD, HEAD_FWD, TABLE, TABLE_Q, TABLE_SCALE

    def session(fn):
        return ort.InferenceSession(str(Path(BUNDLE) / fn), providers=["CPUExecutionProvider"])
    if (Path(BUNDLE) / TABLE_Q).exists():
        q, scale = np.load(Path(BUNDLE) / TABLE_Q), np.load(Path(BUNDLE) / TABLE_SCALE)
        emb = q[page["ids"]].astype(np.float32) * scale[page["ids"]]
    else:
        emb = session(TABLE).run(["out"], {"ids": page["ids"]})[0]
    x = np.concatenate([_full_pool(emb, page["members"]), page["feats"]], 1)[None]
    if (Path(BUNDLE) / HEAD_FWD).exists():
        h0 = np.zeros((1, 1, session(HEAD_FWD).get_inputs()[1].shape[2]), dtype=np.float32)
        logits = sum(session(fn).run(["logits"], {"x": x, "h_in": h0})[0][0]
                     for fn in (HEAD_FWD, HEAD_BWD))
    else:
        logits = session(HEAD).run(["logits"], {"x": x})[0][0]
    return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)


@pytest.mark.skipif(not BUNDLE, reason="set HTMLSIFT_BUNDLE to a local mini bundle dir")
@pytest.mark.parametrize("chunk", [CHUNK, 4])
def test_real_model_matches_full_table(monkeypatch, chunk):
    from htmlsift import Extractor
    from htmlsift._artifacts import TABLE_Q4
    from htmlsift.core.prep_page import prep_page
    from htmlsift.core.render import parse, render_tree

    monkeypatch.setattr(onnx_infer, "CHUNK", chunk)
    ex = Extractor(bundle_dir=BUNDLE)
    html = (DATA / "sample.html").read_text(encoding="utf-8")
    blocks, probs = ex.extract(html, with_blocks=True)
    assert chunk == CHUNK or len(blocks) > 3 * chunk          # the small chunk really splits
    if (Path(BUNDLE) / TABLE_Q4).exists():
        assert probs.shape == (len(blocks),) and probs.dtype == np.float32
        assert np.all((probs >= 0.0) & (probs <= 1.0))
        return
    lines, src = render_tree(parse(html))
    m = ex.model
    page = prep_page(m.tok, blocks, m.window, cap=m.cap, feats=m.features(lines, src))
    ref = _reference_probs(page)
    np.testing.assert_allclose(probs, ref, atol=1e-5)
    assert ((probs > 0.5) == (ref > 0.5)).all()


@pytest.mark.skipif(not BUNDLE, reason="set HTMLSIFT_BUNDLE to a local mini bundle dir")
def test_real_struct_chunk_parity(monkeypatch):
    from htmlsift import Extractor
    from htmlsift._artifacts import TABLE_Q4

    if not (Path(BUNDLE) / TABLE_Q4).exists():
        pytest.skip("HTMLSIFT_BUNDLE is not a struct bundle")
    html = (DATA / "sample.html").read_text(encoding="utf-8")
    ex = Extractor(bundle_dir=BUNDLE)
    monkeypatch.setattr(onnx_infer, "CHUNK", CHUNK)
    blocks, ref = ex.extract(html, with_blocks=True)
    assert len(blocks) > 3 * 4
    monkeypatch.setattr(onnx_infer, "CHUNK", 4)
    blocks_c, probs_c = ex.extract(html, with_blocks=True)
    assert blocks_c == blocks
    np.testing.assert_allclose(probs_c, ref, atol=1e-5)
    assert int(((probs_c > 0.5) != (ref > 0.5)).sum()) == 0


def test_npy_table_q4_unpacks_exact(tmp_path):
    rng = np.random.default_rng(7)
    q4 = rng.integers(0, 16, size=(20, 8), dtype=np.uint8)
    packed = q4[:, 0::2] | (q4[:, 1::2] << 4)
    scale = rng.uniform(0.01, 0.2, size=(20, 1)).astype(np.float16)
    vmin = rng.uniform(-1.0, 0.0, size=(20, 1)).astype(np.float16)
    np.save(tmp_path / "q4.npy", packed)
    np.save(tmp_path / "s.npy", scale)
    np.save(tmp_path / "m.npy", vmin)
    ids = np.array([3, 0, 19, 3], dtype=np.int64)
    emb = _npy_table_q4(tmp_path / "q4.npy", tmp_path / "s.npy", tmp_path / "m.npy")(ids)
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

    monkeypatch.setattr(onnx_infer, "CHUNK", 3)
    got = _pool_page(lambda ids: table[ids], {"tok": tok, "blocks": blocks, "cap": 0})
    np.testing.assert_array_equal(got, ref)
