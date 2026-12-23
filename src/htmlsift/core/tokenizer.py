"""Adapter: a `tokenizers.Tokenizer` presented with the transformers fast-tokenizer
call shape that `prep_page` expects, so the default install tokenizes with the small
`tokenizers` library and needs no `transformers` or `torch`.

`prep_page` calls the tokenizer as
`tok(text, add_special_tokens=True, return_offsets_mapping=True,
 return_special_tokens_mask=True, ...)` and reads `input_ids`, `offset_mapping` and
`special_tokens_mask` off the result. The `tokenizers` library carries the same
information on its `Encoding` object under different names, so this wraps the two up.
"""
import gzip
import json

from tokenizers import AddedToken, Tokenizer
from tokenizers.models import BPE

_BPE_OPT_KEYS = (
    "dropout",
    "unk_token",
    "continuing_subword_prefix",
    "end_of_word_suffix",
    "fuse_unk",
    "byte_fallback",
    "ignore_merges",
)


def _load_tokenizer(raw):
    """Build a tokenizers.Tokenizer from raw JSON bytes.

    For BPE tokenizers, constructs BPE(vocab, merges) directly and attaches it to a
    shell Tokenizer loaded without vocab/merges. This avoids serde_json materializing
    a large untyped JSON AST inside Rust (~42 MB lower load peak, ~20 MB lower live
    RSS on Linux, ~130 MB lower untrimmed RSS on macOS/Windows). Non-BPE tokenizers
    fall back to Tokenizer.from_buffer.
    """
    data = json.loads(raw)
    model = data.get("model")
    if not isinstance(model, dict) or model.get("type") != "BPE":
        del data
        return Tokenizer.from_buffer(raw)
    vocab = model.pop("vocab", None)
    merges = model.pop("merges", None)
    if vocab is None or merges is None:
        del data
        return Tokenizer.from_buffer(raw)
    if merges:
        merges = (
            [tuple(m.split(" ")) for m in merges]
            if isinstance(merges[0], str)
            else list(map(tuple, merges))
        )
    kw = {k: model[k] for k in _BPE_OPT_KEYS if model.get(k) is not None}
    added = data.pop("added_tokens", None) or []
    model["vocab"] = {}
    model["merges"] = []
    data["added_tokens"] = []
    tk = Tokenizer.from_str(json.dumps(data))
    del data
    tk.model = BPE(vocab, merges, **kw)
    if added:
        special = [
            AddedToken(t["content"], single_word=t["single_word"], lstrip=t["lstrip"],
                       rstrip=t["rstrip"], normalized=t["normalized"], special=True)
            for t in added if t["special"]
        ]
        regular = [
            AddedToken(t["content"], single_word=t["single_word"], lstrip=t["lstrip"],
                       rstrip=t["rstrip"], normalized=t["normalized"], special=False)
            for t in added if not t["special"]
        ]
        if special:
            tk.add_special_tokens(special)
        if regular:
            tk.add_tokens(regular)
    return tk


class FastTokenizer:
    """A `tokenizers.Tokenizer` callable like a transformers fast tokenizer:
    `tok(text)` -> `{"input_ids", "offset_mapping", "special_tokens_mask"}`.

    Truncation and padding are disabled so a long page reaches the encoder windowing
    intact -- `prep_page` windows the sequence, the tokenizer must never cut it. The
    special-token post-processor and normalizer baked into `tokenizer.json` are
    applied by `encode`, so the ids, offsets and mask match what the model was
    trained on."""

    def __init__(self, tk):
        tk.no_truncation()
        tk.no_padding()
        self._tk = tk

    @classmethod
    def from_file(cls, path):
        """Load `tokenizer.json` or `tokenizer.json.gz` at `path`."""
        if str(path).endswith(".gz"):
            with gzip.open(path, "rb") as f:
                return cls(_load_tokenizer(f.read()))
        with open(path, "rb") as f:
            return cls(_load_tokenizer(f.read()))

    def __call__(self, text, add_special_tokens=True, **_ignored):
        enc = self._tk.encode(text, add_special_tokens=add_special_tokens)
        return {"input_ids": enc.ids,
                "offset_mapping": enc.offsets,
                "special_tokens_mask": enc.special_tokens_mask}
