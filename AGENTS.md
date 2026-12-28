# AGENTS.md — htmlsift

## What this is

A pip-installable web main-content extractor. HTML string in, clean
text / HTML / markdown out, using the trained pure-NumPy `mini` model
(int4-asym mmap table + StructNet + BiGRU, CPU, no PyTorch or onnxruntime).
Apache-2.0. This is the production inference package; model training, the
311M `base` teacher, and reproduction live in `htmlsift-research`.

Model weights (4.7 MB) are not committed to git. They are staged into
`src/htmlsift/weights/` (gitignored) at wheel build / release time from
`koivualeksi/htmlsift-release` pinned by commit SHA and SHA-256 digest
(see `src/htmlsift/_artifacts.py` and `tools/stage_weights.py`), so
installed wheels work completely offline with zero runtime downloads.

## Licence and dependencies

Apache-2.0. Rendering and serialization are lxml-only, and the package
keeps its dependency tree free of GPL-licensed code — that is what lets it
stay Apache-2.0. Changes that pull in a GPL dependency (for example
`html2text`) won't be accepted into the project.

## Layout

- `src/htmlsift/` — the package. Public API in `extractor.py`
  (`Extractor`, `PageTooLarge`, `extract`); model assembly in `loader.py`;
  bundled weight paths and SHA-256 digests in `_artifacts.py`; CLI in
  `cli.py`; staged weights in `weights/` (gitignored).
- `src/htmlsift/core/` — the pipeline: parse/render, prep, features,
  struct_features, tokenizer, pure-NumPy inference (`numpy_infer.py`).
- `tools/stage_weights.py` — stdlib-only script to stage/verify weights
  into `src/htmlsift/weights/`.
- `tests/` — golden and unit tests.

## Working with the code

- Stage weights once in a fresh checkout: `python tools/stage_weights.py`
- Lint: `ruff check src tests tools/stage_weights.py`
- Test: `pytest -q` (uses `HTMLSIFT_BUNDLE` if set, otherwise staged
  `src/htmlsift/weights/`).

## Resources

- `htmlsift-research` — training, evaluation, and reproduction:
  https://github.com/koivualeksi/htmlsift-research
