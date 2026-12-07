"""Manifest / artifacts unit tests (no bundle): manifest parsing, z-score tuple assembly,
and local bundle path resolution."""
import json

import pytest

from htmlsift import loader
from htmlsift._artifacts import (
    HEAD,
    HEAD_BWD,
    HEAD_FWD,
    TABLE,
    TABLE_Q,
    TABLE_SCALE,
    Manifest,
    resolve_bundle,
)
from htmlsift.core.features import _zscore_idx
from htmlsift.loader import _zscore_from_manifest


def test_manifest_from_file(tmp_path):
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps({"mode": "mini", "feats": "ABC",
                             "zscore": {"mean": [1.0, 2.0], "std": [3.0, 4.0]}, "cap": 0}),
                 encoding="utf-8")
    m = Manifest.from_file(p)
    assert m.mode == "mini" and m.feats == "ABC"
    assert m.window == 8192 and m.cap == 0 and m.hidden is None     # defaults / absent
    assert m.zscore_mean == [1.0, 2.0] and m.zscore_std == [3.0, 4.0]


def test_zscore_from_manifest_mini():
    m = Manifest(mode="mini", feats="ABC", zscore_mean=[1.0, 2.0], zscore_std=[3.0, 4.0])
    idx, mean, std = _zscore_from_manifest(m)
    assert idx == _zscore_idx("ABC")
    assert list(mean) == [1.0, 2.0] and list(std) == [3.0, 4.0]


def test_zscore_from_manifest_text_only_is_none():
    assert _zscore_from_manifest(Manifest(mode="base", feats=None)) is None


def test_zscore_from_manifest_length_mismatch_raises():
    m = Manifest(mode="mini", feats="ABC", zscore_mean=[1.0], zscore_std=[3.0])
    with pytest.raises(ValueError):
        _zscore_from_manifest(m)


def test_resolve_bundle_local_dir(tmp_path):
    mini = resolve_bundle("mini", local_dir=tmp_path)
    assert mini["table"] == tmp_path / TABLE and mini["head"] == tmp_path / HEAD
    assert set(mini) == {"table", "head", "tokenizer", "manifest"}
    assert set(resolve_bundle("base", local_dir=tmp_path)) == {"config", "weights",
                                                               "tokenizer", "manifest"}


def test_resolve_bundle_local_dir_npy(tmp_path):
    (tmp_path / TABLE_Q).write_bytes(b"")
    mini = resolve_bundle("mini", local_dir=tmp_path)
    assert set(mini) == {"table_q", "table_scale", "head_fwd", "head_bwd", "tokenizer",
                         "manifest"}
    assert (mini["table_q"], mini["table_scale"]) == (tmp_path / TABLE_Q, tmp_path / TABLE_SCALE)
    assert (mini["head_fwd"], mini["head_bwd"]) == (tmp_path / HEAD_FWD, tmp_path / HEAD_BWD)


@pytest.mark.parametrize("npy", [True, False])
def test_load_model_passes_layout_to_load_mini(monkeypatch, tmp_path, npy):
    if npy:
        (tmp_path / TABLE_Q).write_bytes(b"")
    (tmp_path / "manifest.json").write_text('{"mode": "mini"}', encoding="utf-8")
    calls = []
    monkeypatch.setattr(loader.FastTokenizer, "from_file", lambda p: None)
    monkeypatch.setattr("htmlsift.core.onnx_infer.load_mini",
                        lambda table, head, threads: calls.append((table, head)))
    loader.load_model("mini", bundle_dir=tmp_path)
    if npy:
        assert calls == [((tmp_path / TABLE_Q, tmp_path / TABLE_SCALE),
                          (tmp_path / HEAD_FWD, tmp_path / HEAD_BWD))]
    else:
        assert calls == [(tmp_path / TABLE, tmp_path / HEAD)]
