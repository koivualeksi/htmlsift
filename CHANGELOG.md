# Changelog

All notable changes to htmlsift are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.6.0] - 2026-12-28

### Changed
- **Bundled `mini` weights (zero runtime downloads):**
  - The 6 pinned `0.5.0` `mini` weight files (4.71 MB uncompressed from
    `koivualeksi/htmlsift-release` commit `86db114`) are now staged into
    `src/htmlsift/weights/` (gitignored) at wheel/sdist build time via stdlib-only
    `tools/stage_weights.py` with SHA-256 verification, and included in Hatch wheel and
    sdist builds. Installed packages work completely offline with no Hugging Face Hub
    requests at runtime. Model weights and inference outputs are unchanged from `0.5.0`
    (fingerprint `416b3189a07affd4`).
  - `_artifacts.py` retains `REPO`, `REVISION`, `Manifest`, and
    `resolve_bundle("mini", local_dir=...)` for local bundle overrides and development;
    `resolve_bundle("mini")` resolves the bundled `src/htmlsift/weights/` directory.
- Dropped `huggingface-hub` from direct dependencies; `pyproject.toml` now declares 4
  direct dependencies (`tokenizers`, `lxml`, `numpy`, `w3lib`).
- `htmlsift --version` now prints `deps: numpy ..., lxml ..., tokenizers ..., w3lib ...`
  instead of separate `mini:` / `base:` backend lines.
- CI and publish workflows now stage and SHA-256-verify weights via
  `tools/stage_weights.py`, lint `tools/stage_weights.py`, run golden tests against the
  bundled weights, and assert all 6 weight files are present inside the built wheel.
- **Docs & benchmarks:** Synced `0.5.0` zero-shot (WebMainBench 7,809 / 545, WCXB
  Dev/Test, DAnIEL) and pretraining pipeline yield (NeMo Curator 1.4.0, `datatrove`
  FineWeb / FineWeb-2) results, streamlined `README.md` and `README.pypi.md` for the
  single-model offline package, and updated `docs/assets/daniel-en-ladder*.svg` to the
  `0.5.0` `mini` cross-lingual policy transfer results (`0.8935` zero-shot → `0.9001` at
  100 EN → `0.9242` at 400 EN across unseen `el`/`pl`/`ru`/`zh`).

### Removed
- Removed the 311M `base` torch model, the `htmlsift[full]` optional extra,
  `core/torch_infer.py`, `core/band.py`, and `docs/assets/gpu_speed_accuracy_lite*.svg`.
  `base` remains in `htmlsift-research` as the GPU distillation teacher for `mini`.
  Passing `mode="base"` to `Extractor()`, `extract()`, `load_model()`,
  `resolve_bundle()`, or `--mode base` now raises a `ValueError` pointing to
  `htmlsift-research`. `mode="mini"` remains accepted as an optional no-op for backwards
  compatibility.
- Removed the legacy ONNX runtime path (`core/onnx_infer.py`, `tests/test_onnx_infer.py`)
  and older `.npy`/ONNX local bundle layouts (`load_model()` now loads only the
  pure-NumPy StructNet + fp16 BiGRU bundle format; non-ONNX unit tests were ported to
  `tests/test_numpy_infer.py`).
- Removed `threads` and `device` keyword arguments from `Extractor.__init__()` and
  `load_model()`, and `--device` from `htmlsift extract`.
- Removed the `htmlsift download` CLI command.

## [0.5.0] - 2026-12-23

### Changed
- **New `mini` architecture and pure-NumPy runtime (no `onnxruntime`):**
  - Replaced the 262k-vocab rank-128 int8 ONNX `mini` model with a 64k pruned BPE
    tokenizer, rank-64 `int4-asym` memory-mapped embedding table, DOM `StructNet`
    encoder, and fp16 Lockstep BiGRU head executed in pure NumPy (`core/numpy_infer.py`).
  - Dropped `onnxruntime` (~50 MB wheel) from default package dependencies.
    `htmlsift --version` now reports `numpy` for `mini`. Legacy ONNX bundles still load
    via `bundle_dir` if `onnxruntime` is installed.
  - **Footprint & speed (Linux, 1 vCPU / 2 GiB Docker, Ryzen 5 3600, WMB `test545`):**
    model download drops **9.0×** (`42.6 -> 4.71 MB`), RSS after load drops **2.4×**
    (`193 -> 80 MB`), worst-page peak RSS drops **1.9×** (`437 -> 235 MB`, below
    `trafilatura`'s `278 MB`), and cold load drops `1,093 -> 221 ms`. Median extraction
    latency moves from `18.9 -> 23.7 ms` (`52.8 -> 42.1 pages/s`), remaining faster than
    `trafilatura` (`26.0 ms` / `38.4 pages/s`).
  - **Zero-shot accuracy (`0.5.0` vs `0.4.0` `mini`):** Neutral `0.8432 -> 0.8742`,
    WCXB Dev `0.8533 -> 0.8625`, WCXB Test `0.8660 -> 0.8903`, DAnIEL 5-lang macro
    `0.8676 -> 0.8951`, WMB all (7,824) `0.8372 -> 0.8492`.
  - The release pin moves to Hub commit `86db114` (`base/` is unchanged).
- Faster BPE tokenizer loading (`core/tokenizer.py`): constructs `BPE(vocab, merges)`
  directly and re-attaches `added_tokens`, avoiding `serde_json` materializing a large
  untyped JSON AST in Rust while preserving non-contiguous token IDs.
- `page_members()` no longer pre-allocates `tok_idx` or `block_spans` lists and
  builds contiguous per-block token ranges directly (`list(range(ti, j))`) with an
  exact fallback for embedded special or zero-width tokens; `apply_cap()` returns
  early without copying or renumbering when no block exceeds `cap`. Cuts
  `page_members` latency by ~25–27% (p50 0.24 → 0.18 ms on 200 real pages, 0/200
  output diffs). Output and model inputs are unchanged.
- `collect_features()` now packs the 30 Group-A ancestor tags plus `has_link` (`<a>`)
  into a single 31-bit integer mask per cached DOM element instead of allocating
  `frozenset` objects and doing per-tag string dict lookups, and unpacks Group-A
  columns in bulk via a 40 KiB 10-bit lookup table. Cuts `collect_features` latency
  by ~23–28% (p50 0.41 → 0.29 ms on 200 real pages, 0/200 output diffs). Output and
  model inputs are unchanged.
- `output="text"` now renders the model's internal lines and marker-free plain text in a
  single DOM walk, dropping the second `render_tree(plain=True)` pass and skipping
  `line_pieces` allocation when `prune()` is not needed (`dedup=True` tracks lightweight
  per-line flags instead). Cuts `output="text"` latency by ~13–15% on 1 CPU thread
  (200 real pages, 0/200 output diffs across `text`, `dedup+drop_title`, `html`,
  `markdown`, and `with_blocks`). Output and model inputs are unchanged.
- Importing `htmlsift` and loading a cached or local bundle no longer imports
  `huggingface_hub`. When every file for the pinned release is already in the local
  Hugging Face cache (`HF_HUB_CACHE` / `HUGGINGFACE_HUB_CACHE` / `HF_HOME`),
  `resolve_bundle()` reads it directly and only imports `huggingface_hub` if a file
  needs to be downloaded. Cuts cold `import htmlsift` time on Linux from ~200 ms to
  ~116 ms (and ~0.6 s on Windows). Output and model inputs are unchanged.

### Fixed
- `output="text"` no longer hits `RecursionError` or quadratic slowdown on deeply nested
  inline tags (e.g. 250 unclosed `<b>` tags) because single-pass inline rendering walks
  each wrap subtree once instead of twice.

## [0.4.1] - 2026-12-10

### Changed
- The lxml floor is lowered to `lxml>=5.1.1,<7` (was `>=6.0.4`), so htmlsift installs
  next to benchmark harnesses that pin an older lxml, such as WebMainBench, whose
  `magic-html` needs `lxml<5.2`. lxml 6 is still recommended: its libxml2 2.14 is what
  the models were trained on. lxml 5.1.1 (libxml2 2.12) parses a few pages differently.
  The score changes are negligible, measured for `mini` against lxml 6.2.1 on Linux:
  WebMainBench 7,809 +0.0001 (32 pages differ), WebMainBench 545 unchanged (0 pages),
  WCXB Dev -0.0000 (19 pages) and Test -0.0001 (5 pages), DAnIEL +0.0033 (76 pages).
  The code and models are unchanged from 0.4.0.

### Fixed
- The README's WebMainBench 7,809 scores for `mini` were measured on lxml 5.1.1, not
  on the lxml 6 the package installed. They are now the lxml 6.2.1 scores: 0.8461 overall
  (was 0.8463), 0.8903 / 0.8466 / 0.8009 on Simple / Mid / Hard (was 0.8904 / 0.8467 /
  0.8010).

## [0.4.0] - 2026-12-07

### Added
- `max_bytes=` on `Extractor.extract()` and `extract()`, and `--max-bytes N` on the CLI:
  a page over the limit raises `PageTooLarge` (a `ValueError`, exported from `htmlsift`)
  before it is parsed, so one very large page cannot exhaust memory on a small machine.
  `bytes` input is measured as given, `str` as UTF-8. The page is never truncated. In the
  CLI the page fails like any other input. Off by default.

### Changed
- New `neutral` models for both `mini` and `base`, replacing the WebMainBench-trained
  weights. Trained on a multilingual multi-type corpus (articles, listings, products,
  services, forums, other) with soft-label distillation for `mini`, so both models are
  zero-shot on WebMainBench, WCXB, and DAnIEL. The release pin moves to Hub commit
  `954f6d0`.
- `mini` memory between pages. onnxruntime no longer keeps a memory arena, so each page's
  memory is freed after it runs instead of held at its peak; this replaces the arena
  shrink for pages estimated above 100 MB. On Linux (glibc), freed heap memory is also
  handed back to the system after the model loads and after pages with more than 1,000
  blocks. On Linux, memory after load drops from about 390 to 235 MB and between pages
  from about 405 to 275 MB; on Windows, between pages from about 280 to 260 MB. Output
  and speed are unchanged.
- `mini` memory on long pages, with a new model bundle format. The embedding table ships
  as two `.npy` arrays that are memory-mapped instead of loaded onto the heap, and the
  BiGRU head ships as its forward and backward halves, run over a page 2,048 lines at a
  time with the state carried across, so the result is exact. Output is unchanged. On
  Linux, memory after load drops by about 35 MB (the table is read from the model file
  and shared between processes), and inference on a 90,000-line page adds about 230 MB
  instead of 1.1 GB. The download stays ~43 MB. A local `bundle_dir` in the earlier
  format still loads.
- `output="text"` no longer writes tables as markdown. A table row is now its non-empty
  cells joined by two spaces (`Downloads  1,240`), with no pipes, no `| --- |` separator
  row and no empty cells. A literal `|` in a cell is kept. Pipes and dashes counted as
  non-alphabetic words in quality filters such as Gopher's. `html` and `markdown` output,
  the model input and the predictions are unchanged.
- `dedup=True` also leaves out a selected line of any length that repeats the selected
  line just before it (`A`, `A` -> `A`), compared as before. Lines with no letters or
  digits are passed over, so a rule or separator between two copies does not keep both.
  `<pre>` lines stay untouched and end a run; data-table rows are never dropped for
  repeating the line before them. Short repeats that are not adjacent are still kept.

## [0.3.1] - 2026-11-26

### Changed
- README and PyPI description: they now open with what the package is for, a quick start
  and the learning curve on labelled articles, and add a "When not to use it" section. The
  package `description` and `keywords` are updated to match. No code or model change; the
  model pin is unchanged.

## [0.3.0] - 2026-11-26

### Added
- `dedup=True` (CLI `--dedup`): leaves out each selected line of 100 or more characters
  that repeats an earlier selected line, keeping the first copy, in `text`, `html` and
  `markdown`. Lines are compared ignoring case, punctuation and markers. Lines in a
  `<pre>` are never deduped. Off by default; `with_blocks=True`, the model input and the
  predictions are unchanged.
- `threshold=` (CLI `--threshold`): a line is kept when its probability is above it,
  0 to 1, default 0.5. Lower keeps more, higher keeps less. Only 0.5 is benchmarked.
  `with_blocks=True` still returns every probability.

### Changed
- New mini model: the embedding table is int8 rank-128 (34.6 MB, was 768 wide and
  202 MB). The release pin moves to Hub commit `a86f08a`; `base/` is unchanged apart from
  its added `tokenizer.json.gz`. The first mini download is ~43 MB, and base fetches the
  5.4 MB gzipped tokenizer instead of the 33 MB plain one.
- Dependencies now have tested bounds: `lxml>=6.0.4,<7`, `tokenizers>=0.21,<0.24`,
  `onnxruntime>=1.20.1`, `numpy>=1.26.4`, `huggingface-hub>=0.26.5`, `w3lib>=2.3.1,<3`
  (was `>=2.5,<3`), and for `[full]` `torch>=2.7.1`, `transformers>=5.1,<6`. Tested on
  Linux: across these ranges the mini model gives the same `text`, `html` and `markdown`
  on 2,040 test pages (onnxruntime before 1.30 shifts probabilities by at most 2.4e-6).
  The base model gives the same line selection on a 13-page sample, except that torch
  2.7-2.12 shifts probabilities by up to 0.014 and can flip a line that sits right at the
  0.5 threshold. lxml 5.x is excluded: its older libxml2 renders some pages differently from
  the libxml2 2.14 the models were trained on. CI now also runs the suite with the lowest
  allowed versions.
- The mini model now mean-pools each block's token embeddings with one vectorized
  segment sum, in batches of 32,768 tokens, instead of a Python loop over blocks.
  Probabilities can differ from before by about 1e-6; on 2,040 test pages no block
  changed side of the 0.5 threshold.
- The mini model's per-page memory estimate is sized for the rank-128 table: 1 KB per
  distinct token id and 12 KB per block (was 12 and 21, sized at 768 wide). Pages
  estimated above 100 MB still give onnxruntime's arena back after they run; with the
  new sizes that is pages with about 8,500 or more blocks. Output is unchanged.
- The tokenizer is read from `tokenizer.json.gz` when the bundle has one, and from
  `tokenizer.json` otherwise, both from the Hub and from a local bundle folder. Pinned
  bundles without the gzipped file load as before.

### Fixed
- A document that parses to no element (only comments, a doctype, an `<?xml?>`
  declaration or other processing instructions; with libxml2 2.11, as in lxml's Windows
  wheels, also a lone BOM or leading NUL bytes) raised
  `lxml.etree.ParserError: Document is empty`. It now returns `""` in every output, and
  `([], [])` with `with_blocks=True`, as an empty string does.
- An unknown `output` (e.g. `output="md"`) raised `ValueError` only after the model had
  run on the page, and not at all with `with_blocks=True`. It now raises before any
  inference, in every case.
- `output="html"` and `output="markdown"` no longer contain text from lines the model
  rejected. They kept whole elements, so the text of a parent element, the text right
  after a kept element and the children of a kept element came back with it. They now
  keep exactly the text of the selected lines, as `output="text"` does. A code block (a
  `<pre>` with no block elements inside) stays whole when any of its lines is selected.
  `text` output, the model input and the predictions are unchanged.
- `output="html"` and `output="markdown"` no longer glue separate lines together
  (`Personal incomePopulation`) when the `<br>` or block element between them was not
  kept; a `<br>` takes its place.
- With `base_url=` (or an absolute `<base href>`), a relative SVG `xlink:href` stayed
  relative in `output="html"` on lxml < 6.1. It is now made absolute on every lxml
  version, as on 6.1+.
- With libxml2 2.14 (lxml's Linux wheels), `output="html"` and `output="markdown"`
  raised `ValueError: All strings must be XML compatible` on pages with C0 control
  characters (such as `\x03` or `&#3;`) in text or attributes. The parser now removes
  them, as libxml2 2.11 (lxml's Windows wheels) already did. Pages without them, and every
  page on Windows, give the same output as before; on Linux, the `text` output and the
  model input of affected pages lose the characters too. None of the 7,825 WebMainBench
  training and test pages contain them.

### Security
- `output="html"` and `output="markdown"` are now cleaned of active content. Kept
  elements could carry `<script>`, `<style>`, event handlers (`onclick=`), `srcdoc` and
  `javascript:` links, and markdown wrote `[text](javascript:...)`. Now the elements the
  model never reads (`script`, `style`, `title`, `meta`, `link`, `base`) and SVG
  `<animate>` / `<set>` are dropped, `on*` and `srcdoc` attributes are removed, and a link
  or source whose scheme is not `http`, `https`, `mailto`, `tel`, `ftp` or relative loses
  its target (its text stays); `data:image/` in `<img src>` is kept. SVG `xlink:href` is
  checked the same way on every lxml version (lxml < 6.1 does not list it as a link
  attribute). A basic cleanup, not a guarantee. `text` output, the model input and the
  predictions are unchanged.

## [0.2.1] - 2026-11-08

### Added
- `htmlsift --version` prints the htmlsift and Python versions and the installed
  backends: onnxruntime for `mini`, torch and transformers for `base`.
- `drop_title=True` in `extract()` and `--drop-title` in the CLI leave out the page title
  that starts the content: the first selected line, when it comes from an `h1`–`h6` or
  `p` element holding only that line and matches the page's `<title>` or `og:title`.
  Applies to `text`, `html` and `markdown`. Off by default.

### Changed
- With w3lib 2.6 or newer, the five bytes windows-1252 leaves undefined (`0x81`, `0x8D`,
  `0x8F`, `0x90`, `0x9D`) decode to C1 control characters, as in browsers, instead of
  `U+FFFD`.
- `output="text"` (the default) returns plain text, as documented. Heading `#`, emphasis,
  inline-code and strikethrough markers, `>` quote prefixes, `* * *` rules and code-fence
  lines are no longer in it; list bullets, ordered-list numbers and table rows stay.
  Literal `#`, `*`, `_` or `|` in the page text are kept. The selected content is the
  same as in 0.2.0, and the model input and predictions are unchanged.
- `text` output renders the page a second time, without markers: about 3 ms per page
  more on one CPU core (mini, measured on CommonCrawl pages).
- The lines as the model scored them, markers included, are still available through
  `with_blocks=True`.

### Fixed
- `output="text"` no longer contains lines made only of invisible characters (zero-width
  spaces and joiners, byte order marks, soft hyphens, control characters), which pages
  use as spacers.
- `mini` memory on very long pages. The embedding step no longer grows with page length
  (a 3M-token page peaked at 39 GB, now 1.2 GB), and pages estimated above 100 MB hand
  their memory back to the system when they finish instead of keeping it for the life
  of the process. Output is unchanged; model time is about 15 % lower on CommonCrawl
  pages.
- `mode="base"` without torch or transformers installed raised a bare
  `No module named 'torch'`, and only after downloading the ~1 GB base bundle. It now
  raises `ImportError` before any download, naming the missing packages and
  `pip install "htmlsift[full]"`. The CLI prints the same message.

## [0.2.0] - 2026-11-02

### Added
- `extract()` accepts `bytes` and decodes them: byte order mark, then `encoding=`, then the
  page's `<meta>` declaration, then utf-8, falling back to cp1252. Legacy charset labels map
  the way browsers read them (`latin1` → cp1252, `shift_jis` → cp932, `gb2312` → gb18030).
- Keyword-only `encoding=` on `Extractor.extract` and `extract`, for a charset known from
  an HTTP or WARC header.
- Dependency: `w3lib` (BSD-3-Clause) for charset sniffing.
- Keyword-only `base_url=` on `Extractor.extract` and `extract`: links and image URLs in
  `html` and `markdown` output are made absolute against it. The page's first
  `<base href>` is resolved against `base_url`; malformed links are left as they are.
  `text` output and `with_blocks` are unaffected.
- `htmlsift extract` command: files, quoted globs or stdin in; the content of a single
  input, or one JSON line per file (`--jsonl` to force), out. Flags `--output`,
  `--mode`, `--device`, `--base-url`, `--encoding`. Failed files are reported as
  records and the run exits with 1.

### Changed
- Input other than `str` or `bytes` raises `TypeError`; `extract(None)` previously
  returned `""`.
- `encoding=` with `str` input raises `TypeError`, since a `str` is already decoded.
- A page with an absolute `<base href>` gets absolute links in `html` and `markdown` output
  even without `base_url`. Previously `<base>` was dropped with `<head>`, leaving its links
  relative.

### Fixed
- Non-utf-8 `bytes` input crashed with `UnicodeDecodeError`.
- `html` and `markdown` output could drop images and other inline content inside a kept
  block, varying from run to run on the same page. `text` output was unaffected.

## [0.1.1] - 2026-09-23

Documentation and packaging metadata only — no code or model changes since 0.1.0.

### Added
- Project URLs in package metadata (research repo, Hugging Face weights, issue tracker).
- PyPI Trusted Publishing workflow (`.github/workflows/publish.yml`).
- Cross-benchmark accuracy table (`base`/`mini` vs trafilatura, readability, resiliparse on
  WMB, WCXB, DAnIEL) and an "Annotation is a policy" section in the README.
- GPU-on-Windows install note (CUDA torch from the PyTorch index).

### Changed
- Stated the model-weight license (Apache-2.0) and added WebMainBench attribution.
- Cited the WebMainBench source paper (Liu et al., *Dripper*, arXiv:2511.23119).
- Clarified model shorthand and tightened copy in the README and the PyPI description.

## [0.1.0] - 2026-09-22

### Added
- Initial release.
- `mini` model (int8 ONNX, runs on CPU) and `base` model (311M encoder, GPU-capable),
  installed via `pip install htmlsift` and `pip install htmlsift[full]` respectively.
- `Extractor(mode, *, bundle_dir, threads, device)` with
  `.extract(html, output=..., with_blocks=...)`, plus the module-level `extract(...)`.
- Output formats: plain text, HTML, and markdown.
- Device selection for `base`: `device="cuda"` / `"cpu"`, auto-detecting a GPU and
  warning on CPU fallback.
- Model bundles fetched from the Hugging Face Hub, pinned to a fixed commit revision.

[Unreleased]: https://github.com/koivualeksi/htmlsift/compare/v0.6.0...HEAD
[0.6.0]: https://github.com/koivualeksi/htmlsift/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/koivualeksi/htmlsift/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/koivualeksi/htmlsift/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/koivualeksi/htmlsift/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/koivualeksi/htmlsift/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/koivualeksi/htmlsift/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/koivualeksi/htmlsift/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/koivualeksi/htmlsift/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/koivualeksi/htmlsift/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/koivualeksi/htmlsift/releases/tag/v0.1.0
