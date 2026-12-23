"""Tokenizer loading from tokenizer.json or tokenizer.json.gz, and which of the two a
bundle resolves to (local dir and hub, with the plain-file fallback)."""
import gzip
import shutil
from pathlib import Path

import pytest
from huggingface_hub.utils import LocalEntryNotFoundError
from tokenizers import Tokenizer
from tokenizers.models import BPE, WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

from htmlsift import _artifacts
from htmlsift._artifacts import TOKENIZER, TOKENIZER_GZ, resolve_bundle
from htmlsift.core.tokenizer import FastTokenizer

TEXT = "the cat sat on the mat , and a dog"


@pytest.fixture
def tok_files(tmp_path):
    """(plain, gz) paths of a tiny word-level tokenizer."""
    vocab = {w: i for i, w in enumerate(["[UNK]", "the", "cat", "sat", "on", "mat", ","])}
    tk = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = Whitespace()
    plain = tmp_path / TOKENIZER
    tk.save(str(plain))
    gz = tmp_path / TOKENIZER_GZ
    with open(plain, "rb") as src, gzip.open(gz, "wb") as dst:
        shutil.copyfileobj(src, dst)
    return plain, gz


def test_gz_and_plain_encode_the_same(tok_files):
    plain, gz = tok_files
    a = FastTokenizer.from_file(plain)(TEXT)
    b = FastTokenizer.from_file(gz)(TEXT)
    assert a == b
    assert a["input_ids"][:3] == [1, 2, 3] and 0 in a["input_ids"]


@pytest.mark.parametrize("present, expected", [
    ([TOKENIZER_GZ], TOKENIZER_GZ),
    ([TOKENIZER], TOKENIZER),
    ([TOKENIZER, TOKENIZER_GZ], TOKENIZER_GZ),
])
def test_local_dir_picks_gz_when_present(tmp_path, present, expected):
    for fn in present:
        (tmp_path / fn).write_bytes(b"")
    for mode in ("mini", "base"):
        assert resolve_bundle(mode, local_dir=tmp_path)["tokenizer"] == tmp_path / expected


def fake_hub(monkeypatch, tmp_path, has_gz):
    """Replace _hf_download and isolate HF_HUB_CACHE; returns requested filenames."""
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty-cache"))
    calls = []

    def download(repo, filename, revision=None):
        calls.append(filename)
        if filename.endswith(TOKENIZER_GZ) and not has_gz:
            raise LocalEntryNotFoundError(f"{filename} not found")
        return f"/cache/{filename}"

    monkeypatch.setattr(_artifacts, "_hf_download", download)
    return calls


def test_hub_falls_back_to_plain_without_gz(monkeypatch, tmp_path):
    calls = fake_hub(monkeypatch, tmp_path, has_gz=False)
    paths = resolve_bundle("mini")
    assert paths["tokenizer"] == Path(f"/cache/mini/{TOKENIZER}")
    assert calls.index(f"mini/{TOKENIZER_GZ}") < calls.index(f"mini/{TOKENIZER}")
    assert len(calls) == len(set(calls)) == 7
    assert set(paths) == {"table_q4", "table_scale", "table_min", "head_npz", "tokenizer",
                          "manifest"}


def test_hub_uses_gz_when_present(monkeypatch, tmp_path):
    calls = fake_hub(monkeypatch, tmp_path, has_gz=True)
    paths = resolve_bundle("base")
    assert paths["tokenizer"] == Path(f"/cache/base/{TOKENIZER_GZ}")
    assert f"base/{TOKENIZER}" not in calls
    assert len(calls) == len(set(calls)) == 4


def test_bpe_fast_load_matches_from_buffer(tmp_path):
    vocab = {"<unk>": 0, "<bos>": 1, "a": 2, "b": 3, "c": 4, "ab": 5, "abc": 6}
    merges = [("a", "b"), ("ab", "c")]
    tk = Tokenizer(BPE(vocab, merges, unk_token="<unk>", fuse_unk=True))
    tk.pre_tokenizer = Whitespace()
    tk.add_special_tokens(["<unk>", "<bos>"])
    tk.post_processor = TemplateProcessing(
        single="<bos> $A", special_tokens=[("<bos>", 1)],
    )
    plain = tmp_path / TOKENIZER
    tk.save(str(plain))
    ref = FastTokenizer(Tokenizer.from_file(str(plain)))
    fast = FastTokenizer.from_file(plain)
    for text in ("abc ab a zzz", "a b c", ""):
        assert fast(text) == ref(text)


def test_bpe_fast_load_preserves_noncontiguous_added_tokens(tmp_path):
    """Non-contiguous added_tokens (like Granite's \\t at id 255968) must keep their
    original vocab IDs rather than being renumbered from the first gap."""
    from tokenizers import AddedToken

    vocab = {"<unk>": 0, "<bos>": 1, "a": 2, "b": 3, "ab": 4, "\t": 5}
    merges = [("a", "b")]
    tk = Tokenizer(BPE(vocab, merges, unk_token="<unk>", fuse_unk=True))
    tk.pre_tokenizer = Whitespace()
    tk.add_special_tokens(["<unk>", "<bos>"])
    tk.add_tokens([AddedToken("\t", normalized=False)])
    plain = tmp_path / TOKENIZER
    tk.save(str(plain))

    ref_tk = Tokenizer.from_file(str(plain))
    fast = FastTokenizer.from_file(plain)
    assert fast._tk.get_vocab() == ref_tk.get_vocab()
    assert fast._tk.id_to_token(2) == "a"
    assert fast._tk.id_to_token(5) == "\t"
    assert fast("a\tab") == FastTokenizer(ref_tk)("a\tab")
