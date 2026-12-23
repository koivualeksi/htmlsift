# htmlsift

[![PyPI](https://img.shields.io/pypi/v/htmlsift)](https://pypi.org/project/htmlsift/)
[![Python](https://img.shields.io/pypi/pyversions/htmlsift)](https://pypi.org/project/htmlsift/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/koivualeksi/htmlsift/blob/main/LICENSE)
[![HF model](https://img.shields.io/badge/%F0%9F%A4%97%20model-htmlsift--release-yellow)](https://huggingface.co/koivualeksi/htmlsift-release)
[![HF Space](https://img.shields.io/badge/%F0%9F%A4%97%20Space-try%20it-blue)](https://huggingface.co/spaces/koivualeksi/htmlsift)

### Main content is a policy.

Main-content extraction and boilerplate removal for web pages: raw HTML in, clean text, HTML or
markdown out, with nav, ads, cookie banners and footers stripped. Built for LLM pretraining
pipelines, RAG, scraping and archiving.

The default **`mini`** model is a **4.7 MB** pure-NumPy line classifier (`int4` embedding table +
DOM `StructNet` + BiGRU) running on CPU with **no PyTorch or ONNX Runtime dependency**
(Apache-2.0, ~80 MB RSS after load, ~42 pages/s on 1 vCPU). Compared against `trafilatura` out of the box:

- **Pretraining yield (30,000 fresh Common Crawl pages, 8k-capped tokens):**
  - **NVIDIA NeMo Curator 1.4.0:** **1.35× faster** than `trafilatura` (`173.1s` vs `232.8s`), **65.2%** English filter survival, **+11.9%\*** DCLM tokens, `+8.0%` FineWeb-Edu ≥ 3, **+8.1%\*** non-English retained tokens (**+5.5%\*** `medu3`).
  - **Hugging Face `datatrove` (FineWeb / FineWeb-2):** **1.60× faster** than `trafilatura` (`34.0` vs `54.2 ms/doc`), **+16.0%\*** English deduped tokens (**+10.0%\*** DCLM, `+3.1%` Edu ≥ 3), **+15.0%\*** FineWeb-2 non-English tokens (`hq_plus` `+4.9%`, `medu3` `+1.5%`, `mdclm` **+52.8%\***).
- **Zero-shot accuracy across public benchmarks (vs. `trafilatura 2.4.0` / benchmark leaderboards):**
  **+13.1 ROUGE-5** (+21.4 vs. WMB paper) on WebMainBench (7,809 pages), **+4.0 F1** (+7.2 vs.
  leaderboard) on WCXB Dev, **+2.6 F1** (+5.7 vs. leaderboard) on WCXB Test, and **+6.8 ROUGE-L**
  on DAnIEL (5 languages).
- **Retrainable to your own policy:** Public benchmarks disagree on boundary cases (titles,
  comments, sidebars, product specs). Because htmlsift learns the keep/drop decision from
  labelled pages instead of hard-coding rules, 25–100 labelled pages shift it to match your
  pipeline.

Compare `htmlsift mini` side-by-side against `trafilatura`, `readability`, and `resiliparse` on
pre-selected pages or paste your own HTML in the browser:
https://huggingface.co/spaces/koivualeksi/htmlsift

Full documentation, diagrams, and per-benchmark breakdowns:
https://github.com/koivualeksi/htmlsift

Research notes:
- [Fast ML HTML Extraction on CPU: Testing htmlsift in FineWeb & NeMo Curator](https://koivualeksi.github.io/blog/htmlsift-pipelines/)
- [Main Content Is a Policy: Why HTML Benchmarks and Pre-Training Pipelines Disagree](https://koivualeksi.github.io/blog/main-content-is-a-policy/)

## Quick start

```bash
pip install htmlsift
```

```python
import htmlsift

text = htmlsift.extract(html)                    # main content as plain text
md = htmlsift.extract(html, output="markdown")   # or output="html"

# FineWeb / datatrove preset (drops repeated blocks and leading page title)
text = htmlsift.extract(html, dedup=True, drop_title=True)
```

Two multilingual models ship, both trained on a benchmark-neutral web corpus so every public
benchmark below is zero-shot:

- **`mini`** (default): pure-NumPy `int4` table + `StructNet` BiGRU for CPU (**4.7 MB**
  download, ~80 MB RSS after load, no PyTorch or `onnxruntime` dependency). `pip install htmlsift`
- **`base`**: 311M 10-layer encoder for GPU or higher-accuracy CPU runs (~1 GB download).
  `pip install htmlsift[full]`

Training scripts and evaluation harnesses live in
[htmlsift-research](https://github.com/koivualeksi/htmlsift-research).

## Pretraining pipeline yield (FineWeb & NeMo Curator)

Across **30,000 fresh pages** from 20 `CC-MAIN-2026-43` Common Crawl WARCs (1,500 pages/WARC),
comparing `htmlsift mini` (`0.5.0`, `output="text", dedup=True, drop_title=True`) in unmodified
**NVIDIA NeMo Curator 1.4.0** (4-way, 6 vCPU Ray) and **Hugging Face `datatrove`** (FineWeb &
FineWeb-2, 6 workers) pipelines (8,192-capped tokens per 1,000 pages; `*` marks 95% WARC-clustered
bootstrap CIs excluding 0):

| pipeline & split | metric (8k-capped) | `htmlsift mini` (0.5.0) | `trafilatura` | rel Δ [95% CI] |
|---|---|---:|---:|---|
| **NeMo Curator EN** | Wall time (30k pages) | **173.1 s** | 232.8 s | **1.35× faster** |
| **NeMo Curator EN** | Retained tokens | **135,677** | 124,554 | **+8.9%\*** [+6.2%, +11.8%] |
| **NeMo Curator EN** | `dclm` tokens | **56,284** | 50,293 | **+11.9%\*** [+8.6%, +15.7%] |
| **NeMo Curator EN** | `edu3` tokens | **11,729** | 10,864 | +8.0% [-0.6%, +18.2%] |
| **NeMo Curator Non-EN** | Retained / `medu3` tokens | **173,119** / **18,229** | 160,133 / 17,276 | **+8.1%\*** / **+5.5%\*** |
| **`datatrove` FineWeb EN** | Extraction mean | **33.95 ms/doc** | 54.16 ms/doc | **1.60× faster** |
| **`datatrove` FineWeb EN** | `deduped` pool tokens | **131,837** | 113,611 | **+16.0%\*** [+12.3%, +19.9%] |
| **`datatrove` FineWeb EN** | `dclm` / `edu3` tokens | **48,053** / **11,212** | 43,700 / 10,876 | **+10.0%\*** / +3.1% |
| **`datatrove` FineWeb-2 Non-EN** | `fw2_final` pool tokens | **226,841** | 197,271 | **+15.0%\*** [+13.4%, +16.7%] |
| **`datatrove` FineWeb-2 Non-EN** | `hq_plus` / `medu3` / `mdclm` | **25,058** / **17,626** / **8,995** | 23,892 / 17,364 / 5,886 | +4.9% / +1.5% / **+52.8%\*** |

## Benchmarks (zero-shot)

Both `0.5.0 mini` and `base` (`0.4.0`, unchanged) were trained without seeing WebMainBench (WMB),
WCXB, or DAnIEL. Every score below is zero-shot out of the box with default settings, measured on
Linux with lxml 6 (libxml2 2.14, the parser the models were trained on):

| benchmark | `htmlsift base` (GPU) | `htmlsift mini` (0.5.0, CPU) | `trafilatura` (board) | `trafilatura 2.4.0` | best CPU heuristic | best GPU LLM |
|---|---:|---:|---:|---:|---|---|
| **WMB 7,809** (ROUGE-5) | **0.8650** | **0.8542** | 0.6402 | 0.7234 | `trafilatura 2.4.0` 0.7234 | `Dripper 0.6B` 0.8779 |
| **WMB 545** (fine-grained) | **0.6544** | **0.6577** | 0.4013 | 0.4821 | `magic-html` 0.4996 | `MinerU-HTML 0.6B` 0.8256 |
| **WCXB Dev** (F1, 1,497) | **0.8549** | **0.8625** | 0.791 | 0.8221 | `rs-trafilatura` 0.859 | `MinerU-HTML 0.6B` 0.827 |
| **WCXB Test** (F1, 511) | **0.8736** | **0.8903** | 0.833 | 0.8643 | `rs-trafilatura` 0.893 | — |
| **DAnIEL** (ROUGE-L, 5 langs) | **0.8615** | **0.8951** | 0.8255 | 0.8268 | `readability` 0.8904 | — |

The `best CPU heuristic` column changes on every benchmark because each heuristic hard-codes one
policy. Zero-shot on CPU, `0.5.0 mini` beats `trafilatura 2.4.0` on every board, leads every CPU
heuristic on WebMainBench by 13–23 points (within 2.4 points of the 0.6B GPU model Dripper;
`base` closes that gap to 1.3 points), clears `rs-trafilatura` on WCXB Dev (`0.8625` vs `0.859`,
within 0.3 points on Test) while ahead of `MinerU-HTML 0.6B` and `ReaderLM-v2 1.5B`, and clears
`readability` on DAnIEL (`0.8951` vs `0.8904`).

## Speed and memory

One CPU thread in a 1 vCPU / 2 GiB Docker container (AMD Ryzen 5 3600, WMB `test545`), extraction only:

| extractor | median ms/page | pages/s | RAM after load (worst page) |
|---|---:|---:|---|
| **`htmlsift mini` (0.5.0)** | **23.7** | **42.1** | **80 MB (235 MB)** |
| `trafilatura` (2.2.0) | 26.0 | 38.4 | 50 MB (278 MB) |
| `readability` (0.9) | 22.3 | 44.8 | 34 MB (134 MB) |
| `resiliparse` (1.0.9) | 1.3 | 742.4 | 27 MB (88 MB) |

On GPU (`NVIDIA RTX PRO 4500 Blackwell`, WMB test545, band attention), `base` sustains **17.8
pages/s** full-pipeline (**29.8 pages/s** model-only; batch-1 p50 **12.5 ms**, p90 **53.0 ms**),
about 15x the full-pipeline throughput of `MinerU-HTML v1.1` (`1.16 pages/s` on RTX 4090).

## Adapt it to your own policy

As a clean test of policy adaptation without language or site leakage, we start from `0.4.0`
`mini` (which trails `readability` zero-shot on DAnIEL's strict news-`<p>` policy), fine-tune
strictly on **English** DAnIEL pages, and evaluate on all **1,214 unseen Greek, Polish, Russian,
and Chinese pages** (3 seeds, int8; `experiments/daniel-en-ladder-neutral-mini.yaml` in
[htmlsift-research](https://github.com/koivualeksi/htmlsift-research)):

- **25 English pages** lift 4-language unseen macro ROUGE-L from `0.8539` to **`0.8867 ± 0.0026`**,
  clearing `readability` (`0.8826`) across four unseen scripts.
- **100 English pages** reach **`0.8999 ± 0.0003`**, and **400 English pages** reach
  **`0.9157 ± 0.0012`**, beating `readability` on every unseen language simultaneously (including
  **+10.7 points on Russian** without a single Russian training page).
- **Fast on CPU:** Warm-starting `mini` on 25–100 pages trains in a few minutes on a laptop CPU.
  The same pattern holds on WCXB Articles (`0.928` to `0.942` at 25 pages, clearing `trafilatura`'s
  `0.937`, and `0.954` at 100 pages).

> **Need a custom model or extraction policy?** If you want htmlsift tuned for your own page
> types, layouts, or pretraining pipeline without setting up labelling and training yourself,
> reach out on [LinkedIn](https://www.linkedin.com/in/aleksikoivu).

## When not to use it

- **Raw speed above all.** `mini` runs at ~42 pages/s per core (1 vCPU, Ryzen 5 3600);
  `resiliparse` is ~18× faster at markedly lower accuracy.
- **Tight memory.** `mini` holds ~80 MB after load (~235 MB worst-page peak on WMB `test545`), and
  a very large page can still grow with page length unless `max_bytes=` is set.
- **Complex tables on GPU budget.** If you already run a 0.6B+ GPU extractor like MinerU-HTML
  specifically for complex HTML tables (`table_edit` / `table_TEDS`), a dedicated VLM/LLM
  extractor still leads there, at ~15x lower throughput.

## Installation

Requires Python 3.10+.

```bash
pip install htmlsift          # mini model (CPU, pure NumPy: tokenizers, lxml, numpy, huggingface-hub, w3lib)
pip install htmlsift[full]    # adds base 311M model (torch + transformers; GPU-capable)
```

Model files download from the Hugging Face Hub on first use (**4.7 MB** for `mini`, ~1 GB for `base`)
and are cached locally. Prefetch with `htmlsift download mini` (or `base`), or set
`HF_HUB_OFFLINE=1` to run from cache only.

lxml 6 is recommended. lxml 5.1.1 and later also work, for environments that pin an older lxml
(such as WebMainBench's `magic-html`), but their older libxml2 parses a few pages differently:
on lxml 5.1.1, `mini` scores move by 0.0001 or less on WebMainBench and WCXB and by +0.0033 on
DAnIEL.

### Memory (`mini`)

Once loaded, `mini` uses **~80 MB** RSS on Linux (**235 MB** worst-page peak on WMB `test545`,
lower than `trafilatura`'s 278 MB; ~2.1 MB memory-mapped `int4` embedding table shared across
workers). Memory grows with page length (~1 KB per rendered line and ~1 KB per distinct token) and
is freed after each page. Set `max_bytes=` (CLI `--max-bytes N`) on 1–2 GB machines to reject
oversized pages before parsing (`PageTooLarge`, a `ValueError`, never truncates).

## Usage

```python
from htmlsift import Extractor

ex = Extractor()                     # defaults to "mini" (CPU-only, pure NumPy)
ex.extract(html)                     # -> str (plain text)
ex.extract(html, output="html")      # keep structure, links, images
ex.extract(html, output="markdown")  # clean markdown: [text](url), ![alt](src)
ex.extract(html, with_blocks=True)   # -> (blocks, probs), raw per-line scores

import htmlsift
htmlsift.extract(html)               # module-level convenience (cached singleton)
```

Using `base` (requires `pip install htmlsift[full]`; only `base` runs on GPU):

```python
ex = Extractor("base")                           # uses GPU if present, else CPU (with a warning)
ex = Extractor("base", device="cuda")            # require GPU
ex = Extractor("base", device="cpu", threads=4)  # force CPU with explicit thread count
```

### Output modes

| `output` | what you get |
|---|---|
| `text` (default) | plain text: no heading, emphasis, code, quote, rule or fence markers; list bullets/numbers stay; table rows join non-empty cells with two spaces (`a  b`) |
| `html` | selected DOM, with structure, links and images kept |
| `markdown` | clean markdown, links and images preserved |

`html` and `markdown` output strip active elements (`script`, `style`, `on*` handlers, `srcdoc`,
non-standard link schemes). This is basic cleanup, not a full security guarantee; run a sanitizer
such as [nh3](https://github.com/messense/nh3) before inserting output into a web page.

### Options

| option | default | summary |
|---|---|---|
| `encoding` | `None` | charset for `bytes` input (e.g. HTTP/WARC header); raises `TypeError` with `str` |
| `base_url` | `None` | resolve relative links/images in `html` and `markdown` output against this URL |
| `drop_title` | `False` | drop the leading line when it matches `<title>` / `og:title` (pretraining preset) |
| `dedup` | `False` | drop repeated long lines (≥100 chars) and adjacent duplicate lines (pretraining preset) |
| `threshold` | `0.5` | keep lines scored above `threshold` (only `0.5` is benchmarked) |
| `max_bytes` | `None` | reject pages larger than `N` bytes with `PageTooLarge` before parsing |
| `with_blocks` | `False` | return `(blocks, probs)` unthresholded, with markdown markers as scored by the model |

## Command line

```bash
htmlsift extract page.html                          # main content of one page
curl -s https://example.com/a | htmlsift extract - --base-url https://example.com/a
htmlsift extract "crawl/*.html" --output markdown > out.jsonl   # one JSON line per file
htmlsift --version                                  # htmlsift, Python and backend versions
```

Flags: `--output`, `--mode`, `--device`, `--base-url`, `--encoding`, `--drop-title`, `--dedup`,
`--threshold`, `--max-bytes`, `--jsonl` (records even for a single file). Failed files emit
`{"path", "error"}` records and exit with `1`. Output is UTF-8.

## License

Apache-2.0. See [LICENSE](https://github.com/koivualeksi/htmlsift/blob/main/LICENSE).

Model weights are distributed from the Hugging Face Hub
([koivualeksi/htmlsift-release](https://huggingface.co/koivualeksi/htmlsift-release)), also under
Apache-2.0.
