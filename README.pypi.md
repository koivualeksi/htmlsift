# htmlsift

[![PyPI](https://img.shields.io/pypi/v/htmlsift)](https://pypi.org/project/htmlsift/)
[![Python](https://img.shields.io/pypi/pyversions/htmlsift)](https://pypi.org/project/htmlsift/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/koivualeksi/htmlsift/blob/main/LICENSE)
[![HF model](https://img.shields.io/badge/%F0%9F%A4%97%20model-htmlsift--release-yellow)](https://huggingface.co/koivualeksi/htmlsift-release)
[![HF Space](https://img.shields.io/badge/%F0%9F%A4%97%20Space-try%20it-blue)](https://huggingface.co/spaces/koivualeksi/htmlsift)
[![Blog](https://img.shields.io/badge/blog-FineWeb%20%26%20NeMo%20Curator-orange)](https://koivualeksi.github.io/blog/htmlsift-pipelines/)
[![Policy note](https://img.shields.io/badge/note-Main%20Content%20Is%20a%20Policy-orange)](https://koivualeksi.github.io/blog/main-content-is-a-policy/)

### Main content is a policy.

Main-content extraction and boilerplate removal for web pages: raw HTML in, clean text, HTML, or
markdown out. Built for LLM pretraining pipelines, RAG, scraping, and archiving.

**4.7 MB** pure-NumPy CPU model bundled in the package (~80 MB RAM, ~42 pages/s on 1 vCPU,
offline with zero runtime downloads). Apache-2.0.

- **Higher pretraining yield:** 1.35–1.60× faster than `trafilatura` in FineWeb (`datatrove`) and
  NeMo Curator, with top English DCLM yield (**+10–12%** vs `trafilatura`, **+16.5%** vs
  `resiliparse`) and **+15%** more FineWeb-2 non-English tokens.
- **Higher zero-shot accuracy:** beats every CPU heuristic on 4 of 5 public boards (WebMainBench,
  WCXB Dev, and 5-language DAnIEL) and outperforms 0.6B–1.5B GPU LLMs on WCXB Dev.
- **Adaptable to your policy:** retrain on 25–100 labelled pages to match your own keep/drop rules.

**Try it:** [HF Space](https://huggingface.co/spaces/koivualeksi/htmlsift) ·
**Docs & diagrams:** [GitHub](https://github.com/koivualeksi/htmlsift)  
**Writeups:** [FineWeb & NeMo Curator](https://koivualeksi.github.io/blog/htmlsift-pipelines/) ·
[Main Content Is a Policy](https://koivualeksi.github.io/blog/main-content-is-a-policy/)

## Quick start

```bash
pip install htmlsift
```

```python
import htmlsift

text = htmlsift.extract(html)                    # plain text (default)
md = htmlsift.extract(html, output="markdown")   # or output="html"

# Pretraining preset (drops repeated blocks and leading page title)
text = htmlsift.extract(html, dedup=True, drop_title=True)
```

Requires Python 3.10+. Installs only 4 direct dependencies (`tokenizers`, `lxml`, `numpy`,
`w3lib`) with **no PyTorch, ONNX Runtime, or `huggingface-hub`**. Model weights (4.7 MB) are
included in the wheel and work completely offline.

Training scripts, the larger 311M `base` teacher model used for distillation, and reproduction
harnesses live in [htmlsift-research](https://github.com/koivualeksi/htmlsift-research).

## Pretraining pipeline yield

Tested as a drop-in extractor in unmodified **NVIDIA NeMo Curator 1.4.0** and **Hugging Face
`datatrove`** (FineWeb & FineWeb-2) pipelines on **30,000 fresh `CC-MAIN-2026-43` pages**
(`output="text", dedup=True, drop_title=True`), compared against `trafilatura`:

| Pipeline (30k CC pages) | Speed vs `trafilatura` | Retained / deduped | DCLM | Edu ≥ 3 |
|---|---|---:|---:|---:|
| **NeMo Curator (EN)** | **1.35× faster** | **+8.9%\*** | **+11.9%\*** | +8.0% |
| **NeMo Curator (Non-EN)** | — | **+8.1%\*** | +15.9% | **+5.5%\*** |
| **FineWeb (`datatrove`, EN)** | **1.60× faster** | **+16.0%\*** | **+10.0%\*** | +3.1% |
| **FineWeb-2 (`datatrove`, Non-EN)** | — | **+15.0%\*** | **+52.8%\*** | +1.5% |

*8,192-capped tokens per 1k pages (`*` = 95% WARC-clustered bootstrap CI excludes 0). Full 4-way
tables (including `resiliparse` and `justext`) and Colab notebooks in
[htmlsift-pipelines](https://github.com/koivualeksi/htmlsift-pipelines) and the
[blog post](https://koivualeksi.github.io/blog/htmlsift-pipelines/).*

## Benchmarks (zero-shot)

Trained on a benchmark-neutral web corpus without seeing WebMainBench (WMB), WCXB, or DAnIEL. All
scores below are zero-shot out of the box with default settings (Linux, lxml 6):

| Benchmark | `htmlsift` (CPU) | `trafilatura 2.4.0` | Best GPU LLM |
|---|---:|---:|---|
| **WMB 7,809** (ROUGE-5) | **0.8542** | 0.7234 | `Dripper 0.6B` 0.8779 |
| **WMB 545** (fine-grained) | **0.6577** | 0.4821 | `MinerU-HTML 0.6B` 0.8256 |
| **WCXB Dev** (F1, 1,497) | **0.8625** | 0.8221 | `MinerU-HTML 0.6B` 0.827 |
| **WCXB Test** (F1, 511) | **0.8903** | 0.8643 | — |
| **DAnIEL** (ROUGE-L, 5 langs) | **0.8951** | 0.8268 | — |

Beats every heuristic extractor on 4 of 5 boards (and sits 0.3 pts behind `rs-trafilatura`'s
`0.893` on WCXB Test). Per-benchmark breakdowns and diagrams are on
[GitHub](https://github.com/koivualeksi/htmlsift#benchmarks-zero-shot).

## Speed and memory

One CPU thread in a 1 vCPU / 2 GiB Docker container (AMD Ryzen 5 3600, WMB `test545`), extraction
only:

| Extractor | Median ms/page | Pages/s | RAM after load (worst page) |
|---|---:|---:|---|
| **`htmlsift`** | **23.7** | **42.1** | **80 MB (235 MB)** |
| `trafilatura` (2.2.0) | 26.0 | 38.4 | 50 MB (278 MB) |
| `readability` (0.9) | 22.3 | 44.8 | 34 MB (134 MB) |
| `resiliparse` (1.0.9) | 1.3 | 742.4 | 27 MB (88 MB) |

`htmlsift` uses ~80 MB RSS after load (~2.1 MB is memory-mapped and shared across worker processes
on Linux), and frees inference memory after each page. On 1–2 GB containers, set `max_bytes=` (CLI
`--max-bytes N`) to reject oversized pages before parsing (`PageTooLarge`, a `ValueError`, never
truncates).

## Adapt to your own policy

No single extraction policy fits every pipeline. Because `htmlsift` is a learned line classifier
rather than a fixed rule set, you can retrain it on a small batch of pages labelled your way using
[htmlsift-research](https://github.com/koivualeksi/htmlsift-research).

Fine-tuning strictly on **English** DAnIEL pages and evaluating on **1,214 unseen Greek, Polish,
Russian, and Chinese pages** (3 seeds, zero language or site overlap):

- **100 English pages** lift 4-language unseen macro ROUGE-L from `0.8935` to **`0.9001`**,
  clearing `readability` on Russian as well as Polish and Chinese.
- **200–400 English pages** reach **`0.9108`** and **`0.9242`**, beating `readability` on every
  unseen language simultaneously (**+4.2 pts** on Russian with zero Russian training pages).
- **Trains in minutes on CPU:** warm-starting on 25–100 pages runs on a standard laptop.

> **Need a custom model or extraction policy?** If you want htmlsift tuned for your own page
> types, layouts, or pretraining pipeline without setting up labelling and training yourself,
> reach out on [LinkedIn](https://www.linkedin.com/in/aleksikoivu).

## Usage

```python
from htmlsift import Extractor

ex = Extractor()                     # loads once on first call, reuse across pages
ex.extract(html)                     # -> str (plain text)
ex.extract(html, output="html")      # keep structure, links, images
ex.extract(html, output="markdown")  # clean markdown: [text](url), ![alt](src)
ex.extract(html, with_blocks=True)   # -> (blocks, probs), raw per-line scores
```

`mode="mini"` is still accepted as an optional no-op for backwards compatibility; `mode="base"`
was removed in `0.6.0` (the 311M `base` teacher remains in
[htmlsift-research](https://github.com/koivualeksi/htmlsift-research)).

### Output modes

| `output` | What you get |
|---|---|
| `text` (default) | Plain text: list bullets/numbers stay, table rows join cells with two spaces (`a  b`) |
| `html` | Selected DOM, with structure, links, and images kept |
| `markdown` | Clean markdown, with links and images preserved |

### Options

| Option | Default | Summary |
|---|---|---|
| `encoding` | `None` | Charset for `bytes` input (e.g. HTTP/WARC header); raises `TypeError` with `str` |
| `base_url` | `None` | Resolve relative links/images in `html` and `markdown` output against this URL |
| `drop_title` | `False` | Drop the leading line when it matches `<title>` / `og:title` (pretraining preset) |
| `dedup` | `False` | Drop repeated long lines (≥100 chars) and adjacent duplicate lines (pretraining preset) |
| `threshold` | `0.5` | Keep lines scored above `threshold` (only `0.5` is benchmarked) |
| `max_bytes` | `None` | Reject pages larger than `N` bytes with `PageTooLarge` before parsing |
| `with_blocks` | `False` | Return `(blocks, probs)` unthresholded, with markdown markers as scored by the model |

lxml 6 is recommended; lxml 5.1.1+ also works (scores move by ≤0.0001 on WMB/WCXB and +0.0033 on
DAnIEL due to older libxml2 parsing). `html` and `markdown` output strip active elements (`script`,
`style`, `on*` handlers, `srcdoc`, non-standard link schemes); run a dedicated sanitizer such as
[nh3](https://github.com/messense/nh3) before inserting output into a web page.

## Command line

```bash
htmlsift extract page.html                          # main content of one page
htmlsift extract page.html --output markdown --base-url https://example.com/page
curl -s https://example.com/a | htmlsift extract - --base-url https://example.com/a
htmlsift extract "crawl/*.html" > out.jsonl         # one JSON record per file
htmlsift --version
```

One file or `-` (stdin) prints the extracted content directly. Multiple files or a quoted glob
(`**` recurses) emit one JSON line per file (`{"path", "content"}` or `{"path", "error"}`),
continuing on errors and exiting with `1` at the end.

| Flag | Summary |
|---|---|
| `--output text\|html\|markdown` | Output format (default `text`) |
| `--base-url URL` | Make links absolute; applies to every input |
| `--encoding ENC` | Charset of the input bytes; applies to every input |
| `--drop-title` | Drop leading page title (`drop_title=True`) |
| `--dedup` | Drop repeated lines (`dedup=True`) |
| `--threshold T` | Keep lines scored above `T` (default `0.5`) |
| `--max-bytes N` | Fail a page over `N` bytes (`max_bytes=N`) |
| `--jsonl` | Always print JSON records, even for a single input |

## When not to use it

- **Raw speed above all.** `htmlsift` runs at ~42 pages/s per core; `resiliparse` is ~18× faster
  at markedly lower accuracy.
- **Tight memory.** Holds ~80 MB after load (~235 MB worst-page peak on WMB `test545`), and very
  large pages scale with length unless `max_bytes=` is set.
- **Complex tables on GPU budget.** Dedicated 0.6B+ GPU extractors like MinerU-HTML still lead on
  complex HTML tables (`table_edit` / `table_TEDS`), at ~15× lower throughput.

## License

Apache-2.0. See [LICENSE](https://github.com/koivualeksi/htmlsift/blob/main/LICENSE).
