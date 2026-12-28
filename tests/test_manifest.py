"""Manifest / artifacts unit tests (no weights required): manifest parsing, z-score tuple
assembly, bundled vs local_dir resolution, and load_model wiring."""
import json
import os
import subprocess
import sys

import pytest

from htmlsift import _artifacts, loader
from htmlsift._artifacts import (
    HEAD_NPZ,
    MINI_FILES,
    TABLE_MIN,
    TABLE_Q4,
    TABLE_SCALE,
    TOKENIZER,
    TOKENIZER_GZ,
    WEIGHTS_SHA256,
    Manifest,
    resolve_bundle,
)
from htmlsift.core.features import _zscore_idx
from htmlsift.loader import _zscore_from_manifest


def _populate_bundle(directory, *, gz=True):
    directory.mkdir(parents=True, exist_ok=True)
    for k, fn in MINI_FILES.items():
        if k != "tokenizer":
            (directory / fn).write_bytes(b"")
    (directory / (TOKENIZER_GZ if gz else TOKENIZER)).write_bytes(b"")
    return directory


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
    assert _zscore_from_manifest(Manifest(mode="mini", feats=None)) is None


def test_zscore_from_manifest_length_mismatch_raises():
    m = Manifest(mode="mini", feats="ABC", zscore_mean=[1.0], zscore_std=[3.0])
    with pytest.raises(ValueError):
        _zscore_from_manifest(m)


def test_weights_sha256_covers_mini_files():
    assert set(WEIGHTS_SHA256) == set(MINI_FILES.values())


def test_resolve_bundle_local_dir(tmp_path):
    mini = resolve_bundle("mini", local_dir=tmp_path)
    assert set(mini) == set(MINI_FILES)
    assert mini["table_q4"] == tmp_path / TABLE_Q4
    assert mini["table_scale"] == tmp_path / TABLE_SCALE
    assert mini["table_min"] == tmp_path / TABLE_MIN
    assert mini["head_npz"] == tmp_path / HEAD_NPZ


@pytest.mark.parametrize("gz", [True, False])
def test_resolve_bundle_packaged_weights(monkeypatch, tmp_path, gz):
    wdir = _populate_bundle(tmp_path / "weights", gz=gz)
    monkeypatch.setattr(_artifacts, "WEIGHTS_DIR", wdir)
    paths = resolve_bundle("mini")
    assert paths["manifest"] == wdir / "manifest.json"
    assert paths["tokenizer"] == wdir / (TOKENIZER_GZ if gz else TOKENIZER)


def test_resolve_bundle_missing_packaged_weights_raises(monkeypatch, tmp_path):
    wdir = _populate_bundle(tmp_path / "weights", gz=True)
    (wdir / TABLE_Q4).unlink()
    monkeypatch.setattr(_artifacts, "WEIGHTS_DIR", wdir)
    with pytest.raises(FileNotFoundError, match="stage_weights.py"):
        resolve_bundle("mini")


def test_resolve_bundle_rejects_base():
    with pytest.raises(ValueError, match="removed in htmlsift 0.6.0"):
        resolve_bundle("base")


def test_load_model_struct_numpy(monkeypatch, tmp_path):
    _populate_bundle(tmp_path, gz=True)
    (tmp_path / "manifest.json").write_text(
        json.dumps({"mode": "mini", "arch": "struct", "feats": "ABC", "strip_md": True,
                    "zscore": {"mean": [1.0, 2.0], "std": [3.0, 4.0]}}),
        encoding="utf-8",
    )
    calls = []
    monkeypatch.setattr(loader.FastTokenizer, "from_file", lambda p: None)
    monkeypatch.setattr(
        loader,
        "load_struct_numpy",
        lambda tbl, head: calls.append((tbl, head)) or (lambda p: p),
    )
    m = loader.load_model("mini", bundle_dir=tmp_path)
    assert m.arch == "struct" and m.strip_md is True
    assert calls == [(
        (tmp_path / TABLE_Q4, tmp_path / TABLE_SCALE, tmp_path / TABLE_MIN),
        tmp_path / HEAD_NPZ,
    )]


def test_load_model_bad_feats_raises(monkeypatch, tmp_path):
    _populate_bundle(tmp_path, gz=True)
    (tmp_path / "manifest.json").write_text(
        json.dumps({"mode": "mini", "arch": "struct", "feats": "AB"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(loader.FastTokenizer, "from_file", lambda p: None)
    with pytest.raises(ValueError, match="ABC"):
        loader.load_model("mini", bundle_dir=tmp_path)


def test_import_and_resolve_never_import_hf_or_ort(tmp_path):
    bdir = _populate_bundle(tmp_path / "bundle", gz=True)
    env = os.environ.copy()
    pkg_root = str(_artifacts.__file__).rsplit("htmlsift", 1)[0]
    env["PYTHONPATH"] = pkg_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    code = (
        "import sys, htmlsift; "
        "from htmlsift._artifacts import resolve_bundle; "
        f"resolve_bundle('mini', local_dir={str(bdir)!r}); "
        "assert 'huggingface_hub' not in sys.modules; "
        "assert 'onnxruntime' not in sys.modules"
    )
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
