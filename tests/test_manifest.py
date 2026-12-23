"""Manifest / artifacts unit tests (no bundle): manifest parsing, z-score tuple assembly,
and local / cached bundle path resolution."""
import json
import os
import subprocess
import sys

import pytest

from htmlsift import _artifacts, loader
from htmlsift._artifacts import (
    BUNDLE_FILES,
    HEAD,
    HEAD_BWD,
    HEAD_FWD,
    REPO,
    REVISION,
    STRUCT_ONNX,
    TABLE,
    TABLE_MIN,
    TABLE_Q,
    TABLE_Q4,
    TABLE_SCALE,
    TOKENIZER,
    TOKENIZER_GZ,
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


def test_resolve_bundle_local_dir_struct(tmp_path):
    (tmp_path / TABLE_Q4).write_bytes(b"")
    mini = resolve_bundle("mini", local_dir=tmp_path)
    assert set(mini) == {"table_q4", "table_scale", "table_min", "struct_onnx", "head_fwd",
                         "head_bwd", "tokenizer", "manifest"}
    assert mini["table_q4"] == tmp_path / TABLE_Q4
    assert mini["table_min"] == tmp_path / TABLE_MIN
    assert mini["struct_onnx"] == tmp_path / STRUCT_ONNX
    assert (mini["head_fwd"], mini["head_bwd"]) == (tmp_path / HEAD_FWD, tmp_path / HEAD_BWD)


def test_load_model_struct_layout(monkeypatch, tmp_path):
    pytest.importorskip("onnxruntime")
    (tmp_path / TABLE_Q4).write_bytes(b"")
    (tmp_path / "manifest.json").write_text(
        json.dumps({"mode": "mini", "arch": "struct", "feats": "ABC", "strip_md": True,
                    "zscore": {"mean": [1.0, 2.0], "std": [3.0, 4.0]}}),
        encoding="utf-8",
    )
    calls = []
    monkeypatch.setattr(loader.FastTokenizer, "from_file", lambda p: None)
    monkeypatch.setattr(
        "htmlsift.core.onnx_infer.load_struct",
        lambda tbl, st, head, threads: calls.append((tbl, st, head, threads)) or (lambda p: p),
    )
    m = loader.load_model("mini", bundle_dir=tmp_path, threads=4)
    assert m.arch == "struct" and m.strip_md is True
    assert calls == [(
        (tmp_path / TABLE_Q4, tmp_path / TABLE_SCALE, tmp_path / TABLE_MIN),
        tmp_path / STRUCT_ONNX,
        (tmp_path / HEAD_FWD, tmp_path / HEAD_BWD),
        4,
    )]


def test_load_model_struct_bad_feats_raises(monkeypatch, tmp_path):
    pytest.importorskip("onnxruntime")
    (tmp_path / TABLE_Q4).write_bytes(b"")
    (tmp_path / "manifest.json").write_text(
        json.dumps({"mode": "mini", "arch": "struct", "feats": "AB"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(loader.FastTokenizer, "from_file", lambda p: None)
    with pytest.raises(ValueError, match="ABC"):
        loader.load_model("mini", bundle_dir=tmp_path)


@pytest.mark.parametrize("npy", [True, False])
def test_load_model_passes_layout_to_load_mini(monkeypatch, tmp_path, npy):
    pytest.importorskip("onnxruntime")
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


def _populate_snapshot(hub_dir, mode, *, gz=True):
    snap = hub_dir / f"models--{REPO.replace('/', '--')}" / "snapshots" / REVISION / mode
    snap.mkdir(parents=True)
    for k, fn in BUNDLE_FILES[mode].items():
        if k != "tokenizer":
            (snap / fn).write_bytes(b"")
    (snap / (TOKENIZER_GZ if gz else TOKENIZER)).write_bytes(b"")
    return snap


@pytest.mark.parametrize("env_var, subdir", [
    ("HF_HUB_CACHE", ""),
    ("HF_HOME", "hub"),
])
@pytest.mark.parametrize("gz", [True, False])
def test_resolve_bundle_warm_cache_skips_download(monkeypatch, tmp_path, env_var, subdir, gz):
    for k in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME"):
        monkeypatch.delenv(k, raising=False)
    hub_dir = tmp_path / subdir if subdir else tmp_path
    snap = _populate_snapshot(hub_dir, "mini", gz=gz)
    monkeypatch.setenv(env_var, str(tmp_path))
    monkeypatch.setattr(_artifacts, "_hf_download",
                        lambda *a, **kw: pytest.fail("should not download when cache is warm"))
    paths = resolve_bundle("mini")
    assert paths["manifest"] == snap / "manifest.json"
    assert paths["tokenizer"] == snap / (TOKENIZER_GZ if gz else TOKENIZER)


def test_resolve_bundle_partial_cache_falls_back_to_download(monkeypatch, tmp_path):
    snap = _populate_snapshot(tmp_path, "mini", gz=True)
    (snap / TABLE_Q4).unlink()
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    calls = []

    def fake_download(repo, filename, revision=None):
        calls.append(filename)
        return str(tmp_path / filename)

    monkeypatch.setattr(_artifacts, "_hf_download", fake_download)
    resolve_bundle("mini")
    assert f"mini/{TABLE_Q4}" in calls


def test_warm_cache_and_local_dir_do_not_import_huggingface_hub(tmp_path):
    hub_dir = tmp_path / "hub"
    snap = _populate_snapshot(hub_dir, "mini", gz=True)
    env = os.environ.copy()
    env["HF_HUB_CACHE"] = str(hub_dir)
    env.pop("HUGGINGFACE_HUB_CACHE", None)
    env.pop("HF_HOME", None)
    pkg_root = str(_artifacts.__file__).rsplit("htmlsift", 1)[0]
    env["PYTHONPATH"] = pkg_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    code = (
        "import sys, htmlsift; "
        "from htmlsift._artifacts import resolve_bundle; "
        "resolve_bundle('mini'); "
        f"resolve_bundle('mini', local_dir={str(snap)!r}); "
        "assert 'huggingface_hub' not in sys.modules"
    )
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
