# htmlsift

[![PyPI](https://img.shields.io/pypi/v/htmlsift)](https://pypi.org/project/htmlsift/)
[![Python](https://img.shields.io/pypi/pyversions/htmlsift)](https://pypi.org/project/htmlsift/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![HF model](https://img.shields.io/badge/%F0%9F%A4%97%20model-htmlsift--release-yellow)](https://huggingface.co/koivualeksi/htmlsift-release)
[![HF Space](https://img.shields.io/badge/%F0%9F%A4%97%20Space-try%20it-blue)](https://huggingface.co/spaces/koivualeksi/htmlsift)
[![Blog](https://img.shields.io/badge/blog-FineWeb%20%26%20NeMo%20Curator-orange)](https://koivualeksi.github.io/blog/htmlsift-pipelines/)
[![Policy note](https://img.shields.io/badge/note-Main%20Content%20Is%20a%20Policy-orange)](https://koivualeksi.github.io/blog/main-content-is-a-policy/)

### Main content is a policy.

Main-content extraction and boilerplate removal for web pages: raw HTML in, clean text, HTML, or
markdown out. Built for LLM pretraining pipelines, RAG, scraping, and archiving.

**4.7 MB** CPU model (~80 MB RAM, ~42 pages/s on 1 vCPU). Apache-2.0.

- **Higher pretraining yield:** 1.35–1.60× faster than `trafilatura` in FineWeb (`datatrove`) and
  NeMo Curator, with top English DCLM yield (**+10–12%** vs `trafilatura`, **+16.5%** vs
  `resiliparse`) and **+15%** more FineWeb-2 non-English tokens.
- **Higher zero-shot accuracy:** beats every CPU heuristic on 4 of 5 public boards (WebMainBench,
  WCXB Dev, and 5-language DAnIEL) and outperforms 0.6B–1.5B GPU LLMs on WCXB Dev.
- **Adaptable to your policy:** retrain on 25–100 labelled pages to match your own keep/drop rules.

**Try it:** [HF Space](https://huggingface.co/spaces/koivualeksi/htmlsift)  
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

Requires Python 3.10+. Weights are included in the package.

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
`0.893` on WCXB Test).

<details>
<summary><b>WebMainBench breakdown (7,809 ROUGE-5 & 545 fine-grained)</b></summary>

Full 7,809-page ROUGE-5 (`output="html"` converted with a fresh `HTML2TextWrapper`):

| Extractor | Hardware | All (7,809) | Simple (2,353) | Mid (3,127) | Hard (2,329) |
|---|---|---:|---:|---:|---:|
| `Dripper 0.6B` | GPU | 0.8779 | — | — | — |
| **`htmlsift`** | **CPU** | **0.8542** | **0.8962** | **0.8554** | **0.8102** |
| `trafilatura 2.4.0` | CPU | 0.7234 | — | — | — |
| `magic-html` | CPU | 0.7138 | — | — | 0.6434 |
| `readability` | CPU | 0.6543 | — | — | — |
| `trafilatura` (WMB paper) | CPU | 0.6402 | — | — | — |
| `resiliparse` | CPU | 0.6290 | — | — | — |

545-page fine-grained benchmark (`output="markdown"`, `USE_LLM=true`, 545/545 pages):

| Extractor | Hardware | Overall | `text_edit` | `code_edit` | `formula_edit` | `table_edit` | `table_TEDS` |
|---|---|---:|---:|---:|---:|---:|---:|
| `MinerU-HTML 0.6B` | GPU | 0.8256 | — | — | — | — | — |
| **`htmlsift`** | **CPU** | **0.6577** | **0.7828** | **0.8256** | **0.7035** | **0.3651** | **0.6115** |
| `magic-html` | CPU | 0.4996 | — | — | — | — | — |
| `trafilatura 2.4.0` (md) | CPU | 0.4821 | 0.8145 | 0.4134 | 0.6904 | 0.1804 | 0.3121 |
| `trafilatura` (md, 2.0.0) | CPU | 0.4013 | — | — | — | — | — |
| `resiliparse` | CPU | 0.2898 | — | — | — | — | — |

</details>

<details>
<summary><b>WCXB breakdown (Dev & Test, 7 page types)</b></summary>

Scored with the official `evaluate.py --per-type` script (`output="text"`):

| Extractor | Dev F1 (1,497) | Test F1 (511) |
|---|---:|---:|
| **`htmlsift`** | **0.8625** | 0.8903 |
| `rs-trafilatura` | 0.859 | **0.893** |
| `MinerU-HTML 0.6B` (GPU) | 0.827 | — |
| `trafilatura 2.4.0` | 0.8221 | 0.8643 |
| `trafilatura` (leaderboard) | 0.791 | 0.833 |
| `dom-smoothie` | 0.762 | 0.808 |
| `ReaderLM-v2 1.5B` (GPU) | 0.741 | — |
| `readability` | 0.675 | 0.726 |

Per-type F1 for `htmlsift`:

| Split | Article | Documentation | Service | Forum | Listing | Product | Collection |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dev (1,497) | 0.944 | 0.922 | 0.862 | 0.788 | 0.701 | 0.647 | 0.693 |
| Test (511) | 0.951 | 0.934 | 0.816 | 0.859 | 0.786 | 0.802 | 0.743 |

</details>

<details>
<summary><b>DAnIEL multilingual breakdown (5 languages, 1,689 articles)</b></summary>

Macro ROUGE-L F1 across Greek, Polish, Russian, English, and Chinese (`output="text"`):

| Extractor | Macro F1 | `el` (273) | `pl` (274) | `ru` (266) | `en` (475) | `zh` (401) |
|---|---:|---:|---:|---:|---:|---:|
| **`htmlsift`** | **0.8951** | 0.9299 | **0.8799** | 0.8357 | 0.8965 | **0.9335** |
| `readability` | 0.8904 | **0.9545** | 0.8401 | **0.8412** | **0.9217** | 0.8946 |
| `trafilatura 2.4.0` | 0.8268 | 0.8607 | 0.8065 | 0.7342 | 0.8864 | 0.8460 |
| `resiliparse` | 0.7094 | 0.7383 | 0.7162 | 0.5556 | 0.7898 | 0.7469 |

</details>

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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/annotation-example-dark.svg">
  <img alt="The same page kept differently under different benchmark annotation policies" src="docs/assets/annotation-example.svg">
</picture>

No single extraction policy fits every pipeline. Because `htmlsift` is a learned line classifier
rather than a fixed rule set, you can retrain it on a small batch of pages labelled your way using
[htmlsift-research](https://github.com/koivualeksi/htmlsift-research).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/daniel-en-ladder-dark.svg">
  <img alt="Cross-lingual policy transfer: htmlsift adapted on English DAnIEL pages and evaluated on 1,214 unseen Greek, Polish, Russian, and Chinese pages" src="docs/assets/daniel-en-ladder.svg">
</picture>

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

<details>
<summary><b>Option details, HTML sanitization & lxml compatibility</b></summary>

- **Bytes and encodings:** Pass raw `bytes` (e.g. `response.content` or a WARC payload) rather
  than upstream-decoded `str`. Charset precedence: BOM → `encoding=` → `<meta charset>` → UTF-8 →
  `cp1252`. Unknown labels are skipped; undecodable bytes become `U+FFFD`.
- **Absolute links (`base_url`):** Resolves the page's first `<base href>` against `base_url` as
  a browser does. Without `base_url`, an absolute `<base href>` is used on its own; malformed
  links stay unchanged; ignored by `output="text"`.
- **Page title (`drop_title=True`):** Drops the first selected line when it comes from an
  `h1`–`h6` or `p` element matching `<title>` or `og:title` (similarity ≥ 0.8 against the full
  title or a segment split at ` | `, ` - `, ` – `, ` : `).
- **Repeated lines (`dedup=True`):** Drops any selected line ≥ 100 chars repeating an earlier
  selected line, and any selected line repeating the one immediately before it (case, punctuation,
  and markers ignored). `<pre>` lines and table rows are preserved.
- **HTML / markdown cleanup:** Drops `script`, `style`, `title`, `meta`, `link`, `base`, SVG
  `<animate>`/`<set>`, `on*` handlers, and `srcdoc`. Links/sources other than `http`, `https`,
  `mailto`, `tel`, `ftp`, relative paths, and `data:image/` in `<img>` lose their target while
  keeping their text. Run a dedicated sanitizer such as [nh3](https://github.com/messense/nh3)
  before inserting output into a web page.
- **lxml versions:** lxml 6 is recommended; lxml 5.1.1+ also works (scores move by ≤0.0001 on
  WMB/WCXB and +0.0033 on DAnIEL due to older libxml2 parsing).

</details>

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

## How it works

<details>
<summary><b>Line-level classification & known limits</b></summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/concept-dark.svg">
  <img alt="htmlsift labels rendered lines, not DOM elements" src="docs/assets/concept.svg">
</picture>

Most extractors classify HTML *elements*. `htmlsift` renders the page to lines, scores each line
in a single pass using three signals — **where it sits** (DOM features), **what it says**
(multilingual token embeddings), and **whole-page context** (a bidirectional recurrent sweep over
all lines) — and keeps lines above the threshold.

Training scripts, the larger teacher model used for distillation, and benchmark reproduction live
in [htmlsift-research](https://github.com/koivualeksi/htmlsift-research).

**Known limits:**
- A standalone hero image that is its own block renders to no text line, so it is not selected
  (inline images inside kept blocks are preserved in `html` and `markdown`).
- `base_url` rewrites `src` but not `srcset` in `html` output (`markdown` uses only `src`).

</details>

## License

Apache-2.0. See [LICENSE](LICENSE).

## References

- **WMB (WebMainBench).** Liu et al., *Dripper: Token-Efficient Main HTML Extraction with a
  Lightweight LM*. [arXiv:2511.23119](https://arxiv.org/abs/2511.23119) ·
  [repo](https://github.com/opendatalab/WebMainBench)
- **WCXB (Web Content Extraction Benchmark).** Foley, *WCXB: A Multi-Type Web Content Extraction
  Benchmark*. [arXiv:2605.21097](https://arxiv.org/abs/2605.21097) ·
  [repo](https://github.com/Murrough-Foley/web-content-extraction-benchmark)
- **DAnIEL.** Mutuvi et al. ([LREC 2020](https://aclanthology.org/2020.lrec-1.509/));
  main-content scoring follows *Multilingual Evaluation of Main Content Extractors for Web Pages*,
  SIGIR 2025 ([ACM](https://dl.acm.org/doi/10.1145/3726302.3730234)).
