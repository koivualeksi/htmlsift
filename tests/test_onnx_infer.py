"""The mini forward: embedding distinct ids once must pool to exactly what embedding every
token did, sessions run without the arena, and only big pages trim the heap. The
real-model check needs a local bundle (HTMLSIFT_BUNDLE)."""
import os
from pathlib import Path

import numpy as np
import pytest

from htmlsift.core import onnx_infer
from htmlsift.core.onnx_infer import TRIM_BLOCKS, load_mini, pool, trim_heap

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


@pytest.mark.skipif(not BUNDLE, reason="set HTMLSIFT_BUNDLE to a local mini bundle dir")
def test_real_model_matches_full_table():
    import onnxruntime as ort

    from htmlsift import Extractor
    from htmlsift._artifacts import HEAD, TABLE
    from htmlsift.core.prep_page import prep_page
    from htmlsift.core.render import parse, render_tree

    ex = Extractor(bundle_dir=BUNDLE)
    html = (DATA / "sample.html").read_text(encoding="utf-8")
    blocks, probs = ex.extract(html, with_blocks=True)
    lines, src = render_tree(parse(html))
    m = ex.model
    page = prep_page(m.tok, blocks, m.window, cap=m.cap, feats=m.features(lines, src))
    table = ort.InferenceSession(str(Path(BUNDLE) / TABLE), providers=["CPUExecutionProvider"])
    head = ort.InferenceSession(str(Path(BUNDLE) / HEAD), providers=["CPUExecutionProvider"])
    emb = table.run(["out"], {"ids": page["ids"]})[0]
    x = np.concatenate([_full_pool(emb, page["members"]), page["feats"]], 1)
    logits = head.run(["logits"], {"x": x[None]})[0][0]
    ref = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
    np.testing.assert_allclose(probs, ref, atol=1e-5)
    assert ((probs > 0.5) == (ref > 0.5)).all()
