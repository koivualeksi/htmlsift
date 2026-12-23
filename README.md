# htmlsift

[![PyPI](https://img.shields.io/pypi/v/htmlsift)](https://pypi.org/project/htmlsift/)
[![Python](https://img.shields.io/pypi/pyversions/htmlsift)](https://pypi.org/project/htmlsift/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![HF model](https://img.shields.io/badge/%F0%9F%A4%97%20model-htmlsift--release-yellow)](https://huggingface.co/koivualeksi/htmlsift-release)
[![HF Space](https://img.shields.io/badge/%F0%9F%A4%97%20Space-try%20it-blue)](https://huggingface.co/spaces/koivualeksi/htmlsift)
[![Blog](https://img.shields.io/badge/blog-FineWeb%20%26%20NeMo%20Curator-orange)](https://koivualeksi.github.io/blog/htmlsift-pipelines/)
[![Policy note](https://img.shields.io/badge/note-Main%20Content%20Is%20a%20Policy-orange)](https://koivualeksi.github.io/blog/main-content-is-a-policy/)

### Main content is a policy.

Main-content extraction and boilerplate removal for web pages: raw HTML in, clean text, HTML or
markdown out, with nav, ads, cookie banners and footers stripped. Built for LLM pretraining
pipelines, RAG, scraping and archiving.

The default **`mini`** model is a **4.7 MB** pure-NumPy line classifier (`int4` embedding table +
DOM `StructNet` + BiGRU) running on CPU with **no PyTorch or ONNX Runtime dependency**
(Apache-2.0, ~80 MB RSS after load, ~42 pages/s on 1 vCPU). Compared against `trafilatura` out of the box:

- **Pretraining yield (30,000 fresh Common Crawl pages, 8k-capped tokens):**
  - **NVIDIA NeMo Curator 1.4.0 (4-way):** **1.35× faster** than `trafilatura` (`173.1s` vs `232.8s`; `resiliparse` `29.2s`), highest English filter survival (`65.2%`), and top English `dclm` / `dclm+edu3` yield (**+11.9%\*** DCLM, `+8.0%` FineWeb-Edu ≥ 3, `+4.8%` DCLM + Edu ≥ 3 vs. `trafilatura`; non-English **+8.1%\*** retained, **+5.5%\*** `medu3`).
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
[htmlsift on Hugging Face Spaces](https://huggingface.co/spaces/koivualeksi/htmlsift).

Read the writeups:
- [Fast ML HTML Extraction on CPU: Testing htmlsift in FineWeb & NeMo Curator](https://koivualeksi.github.io/blog/htmlsift-pipelines/) ([Colab reproductions](https://github.com/koivualeksi/htmlsift-pipelines))
- [Main Content Is a Policy: Why HTML Benchmarks and Pre-Training Pipelines Disagree](https://koivualeksi.github.io/blog/main-content-is-a-policy/) — 3-way ablation (`n = 1,497`) across WMB, Neutral, and WCXB showing why benchmarks split by 4–10 F1 points and why Datatrove and NeMo Curator invert extractor rankings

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

Both are retrainable on your own labels. Training scripts and evaluation harnesses live in
[htmlsift-research](https://github.com/koivualeksi/htmlsift-research).

## Pretraining pipeline yield (FineWeb & NeMo Curator)

Benchmark F1 only measures extraction in isolation. In pretraining pipelines, extracted text still
has to survive heuristic filters, deduplication, and quality scoring (DCLM, FineWeb-Edu).

Across **30,000 fresh pages** from 20 `CC-MAIN-2026-43` Common Crawl WARCs (1,500 pages/WARC),
`htmlsift mini` (`output="text", dedup=True, drop_title=True`) was tested in unmodified
**NVIDIA NeMo Curator 1.4.0** and **Hugging Face `datatrove`** (FineWeb & FineWeb-2) pipelines.
All token counts below are **8,192-capped** per 1,000 input pages; `*` marks 95% WARC-clustered
bootstrap CIs (5,000 replicates) that exclude 0. Full writeup:
[koivualeksi.github.io/blog/htmlsift-pipelines](https://koivualeksi.github.io/blog/htmlsift-pipelines/) ·
Colab notebooks: [koivualeksi/htmlsift-pipelines](https://github.com/koivualeksi/htmlsift-pipelines).

### NVIDIA NeMo Curator 1.4.0 (4-way, English, 6 vCPU Ray)

| metric (GPT-2 tokens / 1k pages) | `htmlsift mini` (0.5.0) | `trafilatura` | `resiliparse` | `justext` |
|---|---:|---:|---:|---:|
| Extraction wall time (30k pages) | **173.1 s** | 232.8 s (1.35× slower) | **29.2 s** (5.9× faster) | 81.7 s (2.1× faster) |
| Kept docs | **188.9** | 182.1 (+3.7%\*) | 186.5 (+1.3%) | 178.3 (+5.9%\*) |
| Retained tokens | 135,677 | 124,554 (+8.9%\*) | 137,323 (-1.2%) | **152,350** (-10.9%\*) |
| **`dclm` tokens** | **56,284** | 50,293 (**+11.9%\***) | 48,304 (**+16.5%\***) | 54,665 (+3.0%) |
| **`edu3` tokens** | 11,729 | 10,864 (+8.0%) | **12,067** (-2.8%) | 11,560 (+1.5%) |
| **`dclm+edu3` tokens** | **9,278** | 8,853 (+4.8%) | 8,475 (+9.5%) | 8,700 (+6.6%) |

`htmlsift mini` also had the highest English heuristic-filter survival (`65.2%` vs `51.4%`
`trafilatura`, `55.5%` `resiliparse`), and on Curator's non-English split yielded **+8.1%\***
more retained tokens and **+5.5%\*** more `medu3` tokens (`+6.3%` `hq_plus`, `+15.9%` `mdclm`) than
`trafilatura`. `resiliparse` remains fastest on raw CPU speed (`29.2 s`).

### Hugging Face `datatrove` (FineWeb & FineWeb-2, vs. `trafilatura`)

Extraction averaged **33.95 ms/doc** for `htmlsift mini` (`0.5.0`) vs **54.16 ms/doc** for
`Trafilatura(favour_precision=True)` (**1.60× faster**, 6 workers):

| split & stage | `htmlsift` docs/1k | `traf.` docs/1k | Δ tokens (8k-capped, 95% CI) |
|---|---:|---:|---|
| **FineWeb EN** — `deduped` (pool) | 141.7 | 143.1 | **+16.0%** [+12.3%, +19.9%] |
| **FineWeb EN** — `deduped` (1s timeout) | 141.6 | 143.0 | **+16.2%** [+12.4%, +20.1%] |
| **FineWeb EN** — `dclm` | 39.1 | 40.0 | **+10.0%** [+5.4%, +15.2%] |
| **FineWeb EN** — `edu3` | 8.7 | 9.1 | +3.1% [-6.7%, +13.6%] |
| **FineWeb-2 Non-EN** — `fw2_final` (pool) | 228.1 | 230.9 | **+15.0%** [+13.4%, +16.7%] |
| **FineWeb-2 Non-EN** — `hq_plus` | 20.3 | 22.8 | +4.9% [-4.4%, +15.6%] |
| **FineWeb-2 Non-EN** — `medu3` | 14.5 | 15.0 | +1.5% [-2.4%, +5.5%] |
| **FineWeb-2 Non-EN** — `mdclm` (sparse) | 3.0 | 2.8 | **+52.8%** [+26.3%, +90.3%] |

*Notes:* Uncapped FineWeb `edu3` is `+29.4%`, skewed by a few documents over 8,192 tokens (the
8k-capped `+3.1%` is the fair figure). On FineWeb-2, `hq_plus` (`+4.9%`) and `medu3` (`+1.5%`)
both move positive in `0.5.0`. The pretraining preset (`dedup=True, drop_title=True`, shown in
[Quick start](#quick-start)) strips repeated blocks and the leading page title.

## Benchmarks (zero-shot)

Pipeline yield gains could in principle come from gaming quality filters. To check extraction
quality directly, both `0.5.0 mini` and `base` (`0.4.0`, unchanged) were trained without seeing
WebMainBench (WMB), WCXB, or DAnIEL. Every score below is zero-shot out of the box with default
settings, measured on Linux with lxml 6 (libxml2 2.14, the parser the models were trained on).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/cpu_speed_accuracy-dark.svg">
  <img alt="htmlsift mini vs heuristic extractors: zero-shot WMB 7,809 ROUGE-5 and ms/page on one CPU core" src="docs/assets/cpu_speed_accuracy.svg">
</picture>

### At a glance

| benchmark | `htmlsift base` (GPU) | `htmlsift mini` (0.5.0, CPU) | `trafilatura` (board) | `trafilatura 2.4.0` | best CPU heuristic | best GPU LLM |
|---|---:|---:|---:|---:|---|---|
| **WMB 7,809** (ROUGE-5) | **0.8650** | **0.8542** | 0.6402 | 0.7234 | `trafilatura 2.4.0` 0.7234 | `Dripper 0.6B` 0.8779 |
| **WMB 545** (fine-grained) | **0.6544** | **0.6577** | 0.4013 | 0.4821 | `magic-html` 0.4996 | `MinerU-HTML 0.6B` 0.8256 |
| **WCXB Dev** (F1, 1,497) | **0.8549** | **0.8625** | 0.791 | 0.8221 | `rs-trafilatura` 0.859 | `MinerU-HTML 0.6B` 0.827 |
| **WCXB Test** (F1, 511) | **0.8736** | **0.8903** | 0.833 | 0.8643 | `rs-trafilatura` 0.893 | — |
| **DAnIEL** (ROUGE-L, 5 langs) | **0.8615** | **0.8951** | 0.8255 | 0.8268 | `readability` 0.8904 | — |

`trafilatura` (board) shows each benchmark's published baseline (WMB paper / WCXB leaderboard / `2.2.0` on DAnIEL); `trafilatura 2.4.0` is freshly evaluated with default settings on Linux (`lxml 6.2.1`, same `HTML2TextWrapper` scorer as `htmlsift` on WMB 7,809 and `USE_LLM=true` on WMB 545).

Notice the `best CPU heuristic` column changes on every benchmark (`trafilatura 2.4.0`, `magic-html`,
`rs-trafilatura`, `readability`) because each heuristic hard-codes one policy (see illustrative
side-by-side policy examples in the **Benchmarks** tab of the
[HF Space](https://huggingface.co/spaces/koivualeksi/htmlsift)). Zero-shot on CPU, `0.5.0 mini`
beats `trafilatura 2.4.0` on every board, leads every CPU heuristic on WebMainBench by 13–23 points
(sitting within 2.4 points of the 0.6B GPU model Dripper; `base` closes that gap to 1.3 points),
clears `rs-trafilatura` on WCXB Dev (`0.8625` vs `0.859`, and within 0.3 points on Test) while ahead
of `MinerU-HTML 0.6B` and `ReaderLM-v2 1.5B`, and clears `readability` on DAnIEL (`0.8951` vs `0.8904`).

<details>
<summary><b>WebMainBench breakdown (full 7,809 & 545 fine-grained)</b></summary>

Full 7,809-page ROUGE-5 (`output="html"` converted with a fresh `HTML2TextWrapper`), broken
down by page difficulty:

| extractor | hardware | All (7,809) | Simple (2,353) | Mid (3,127) | Hard (2,329) |
|---|---|---:|---:|---:|---:|
| `Dripper 0.6B` | GPU | 0.8779 | — | — | — |
| **`htmlsift base`** | **GPU** | **0.8650** | — | — | — |
| **`htmlsift mini` (0.5.0)** | **CPU** | **0.8542** | **0.8962** | **0.8554** | **0.8102** |
| `trafilatura 2.4.0` | CPU | 0.7234 | — | — | — |
| `magic-html` | CPU | 0.7138 | — | — | 0.6434 |
| `readability` | CPU | 0.6543 | — | — | — |
| `trafilatura` (WMB paper) | CPU | 0.6402 | — | — | — |
| `resiliparse` | CPU | 0.6290 | — | — | — |

On Hard pages, `0.5.0 mini` is +16.7 points above `magic-html`.

On the 545-page fine-grained benchmark (`output="markdown"`, `USE_LLM=true`, 545/545 pages),
which scores text, code, math formulas and tables separately:

| extractor | hardware | Overall | `text_edit` | `code_edit` | `formula_edit` | `table_edit` | `table_TEDS` |
|---|---|---:|---:|---:|---:|---:|---:|
| `MinerU-HTML 0.6B` | GPU | 0.8256 | — | — | — | — | — |
| **`htmlsift mini` (0.5.0)** | **CPU** | **0.6577** | **0.7828** | **0.8256** | **0.7035** | **0.3651** | **0.6115** |
| **`htmlsift base`** | **GPU** | **0.6544** | **0.7748** | **0.7941** | **0.6921** | **0.3849** | **0.6261** |
| `magic-html` | CPU | 0.4996 | — | — | — | — | — |
| `trafilatura 2.4.0` (md) | CPU | 0.4821 | 0.8145 | 0.4134 | 0.6904 | 0.1804 | 0.3121 |
| `trafilatura` (md, 2.0.0) | CPU | 0.4013 | — | — | — | — | — |
| `resiliparse` | CPU | 0.2898 | — | — | — | — | — |

</details>

<details>
<summary><b>WCXB breakdown (Dev & Test, 7 page types)</b></summary>

Scored with the official `evaluate.py --per-type` script (unfiltered, `output="text"`):

| extractor | Dev F1 (1,497) | Test F1 (511) |
|---|---:|---:|
| **`htmlsift mini` (0.5.0)** | **0.8625** | **0.8903** |
| `rs-trafilatura` | 0.859 | 0.893 |
| **`htmlsift base`** | **0.8549** | **0.8736** |
| `MinerU-HTML 0.6B` (GPU) | 0.827 | — |
| `trafilatura 2.4.0` | 0.8221 | 0.8643 |
| `trafilatura` (leaderboard) | 0.791 | 0.833 |
| `dom-smoothie` | 0.762 | 0.808 |
| `ReaderLM-v2 1.5B` (GPU) | 0.741 | — |
| `readability` | 0.675 | 0.726 |

Per-type F1 across the 7 WCXB page types:

| model / split | Article | Documentation | Service | Forum | Listing | Product | Collection |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base` Dev (1,497) | 0.934 | 0.937 | 0.861 | 0.767 | **0.725** | 0.633 | 0.666 |
| `base` Test (511) | 0.929 | 0.962 | 0.807 | 0.806 | 0.775 | 0.809 | 0.732 |
| `mini` (0.5.0) Dev (1,497) | **0.944** | 0.922 | **0.862** | **0.788** | 0.701 | **0.647** | **0.693** |
| `mini` (0.5.0) Test (511) | **0.951** | 0.934 | 0.816 | **0.859** | **0.786** | 0.802 | **0.743** |

Precision / recall: `0.8303 / 0.9342` (`base`) and `0.8570 / 0.9147` (`0.5.0 mini`) on Dev;
`0.8466 / 0.9472` (`base`) and `0.8909 / 0.9294` (`0.5.0 mini`) on Test.

</details>

<details>
<summary><b>DAnIEL multilingual breakdown (5 languages, 1,689 articles)</b></summary>

1,689 news articles across Greek, Polish, Russian, English, and Chinese (`output="text"`,
macro ROUGE-L F1 over the 5 languages):

| extractor | macro F1 | `el` (273) | `pl` (274) | `ru` (266) | `en` (475) | `zh` (401) |
|---|---:|---:|---:|---:|---:|---:|
| **`htmlsift mini` (0.5.0)** | **0.8951** | 0.9299 | **0.8799** | 0.8357 | 0.8965 | 0.9335 |
| `readability` | 0.8904 | **0.9545** | 0.8401 | **0.8412** | **0.9217** | 0.8946 |
| **`htmlsift base`** | **0.8615** | 0.8722 | 0.8106 | 0.7783 | 0.9083 | **0.9382** |
| `trafilatura 2.4.0` | 0.8268 | 0.8607 | 0.8065 | 0.7342 | 0.8864 | 0.8460 |
| `trafilatura 2.2.0` | 0.8255 | 0.8812 | 0.8050 | 0.7275 | 0.8859 | 0.8277 |
| `resiliparse` | 0.7094 | 0.7383 | 0.7162 | 0.5556 | 0.7898 | 0.7469 |

`0.5.0 mini` clears `readability` overall (`0.8951` vs `0.8904`), `trafilatura 2.4.0` (+6.8 pts),
and `resiliparse` (+18.6 pts) zero-shot across Latin, Greek, Cyrillic, and Chinese scripts. Macro
precision / recall: `0.8838 / 0.9465` (`0.5.0 mini`), `0.8097 / 0.9697` (`base`), `0.8942 / 0.9059`
(`readability`), `0.7855 / 0.9340` (`trafilatura`).

</details>

## Speed and memory

One CPU thread in a 1 vCPU / 2 GiB Docker container (AMD Ryzen 5 3600, WMB `test545`), extraction only:

| extractor | median ms/page | pages/s | RAM after load (worst page) |
|---|---:|---:|---|
| **`htmlsift mini` (0.5.0)** | **23.7** | **42.1** | **80 MB (235 MB)** |
| `trafilatura` (2.2.0) | 26.0 | 38.4 | 50 MB (278 MB) |
| `readability` (0.9) | 22.3 | 44.8 | 34 MB (134 MB) |
| `resiliparse` (1.0.9) | 1.3 | 742.4 | 27 MB (88 MB) |

`mini` runs faster than `trafilatura` (1.1× median/mean, 1.4× p90; 1.8–2.2× on `<4k`-token pages),
about level with `readability`, and ~18× slower than `resiliparse` (which trades away ~22 ROUGE-5
points on WMB). Compared to `0.4.1` in the same container (`18.9 ms` median, `193 MB` after load,
`437 MB` worst page), `0.5.0` cuts RAM by 1.9–2.4× and model download by 9× (`42.6 → 4.7 MB`)
while dropping `onnxruntime`. About 2.1 MB of `mini`'s footprint is the memory-mapped `int4`
embedding table, shared across worker processes on Linux.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/gpu_speed_accuracy_lite-dark.svg">
  <img alt="htmlsift base 0.4.0 vs MinerU-HTML v1.1: GPU throughput and WMB 7,809 ROUGE-5" src="docs/assets/gpu_speed_accuracy_lite.svg">
</picture>

On GPU (`NVIDIA RTX PRO 4500 Blackwell`, WMB test545, band attention), `base` sustains **17.8
pages/s** full-pipeline (**29.8 pages/s** model-only; batch-1 p50 **12.5 ms**, p90 **53.0 ms**),
about 15x the full-pipeline throughput of `MinerU-HTML v1.1` (`1.16 pages/s` on RTX 4090).

## Adapt it to your own policy

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/annotation-example-dark.svg">
  <img alt="The same page kept differently under different benchmark annotation policies" src="docs/assets/annotation-example.svg">
</picture>

No single extraction policy fits every pipeline. One team wants comments and bylines kept;
another strips everything except body prose; a third extracts product specs or forum threads.
Because htmlsift is a learned line classifier rather than a fixed rule set, you can retrain it
on a small batch of pages labelled your way.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/daniel-en-ladder-dark.svg">
  <img alt="Cross-lingual policy transfer: 0.4.0 htmlsift mini adapted on English DAnIEL pages and evaluated on 1,214 unseen Greek, Polish, Russian, and Chinese pages" src="docs/assets/daniel-en-ladder.svg">
</picture>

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
  `0.937`, and `0.954` at 100 pages); more varied layouts (product or listing pages) typically
  need more labelled pages than articles.

<details>
<summary><b>Cross-lingual adaptation breakdown (3 seeds, el / pl / ru / zh)</b></summary>

ROUGE-L F1 for `0.4.0` `mini` (int8, 3-seed mean ± std) trained on nested subsets of English
DAnIEL pages (`val` = 75 domain-disjoint English pages) and evaluated strictly on the 1,214
non-English pages (`el` 273, `pl` 274, `ru` 266, `zh` 401; only 3/1,214 test pages share a domain
with English):

| English pages | 4-lang macro | `el` (273) | `pl` (274) | `ru` (266) | `zh` (401) |
|---:|---:|---:|---:|---:|---:|
| 0 (`0.4.0` int8 init) | 0.8539 | 0.8980 | 0.8578 | 0.7610 | 0.8989 |
| 25 | **0.8867 ± 0.0026** | 0.9347 ± 0.0041 | **0.8791 ± 0.0028** | 0.8115 ± 0.0024 | **0.9216 ± 0.0017** |
| 50 | **0.8930 ± 0.0042** | 0.9389 ± 0.0032 | **0.8841 ± 0.0040** | 0.8235 ± 0.0073 | **0.9253 ± 0.0024** |
| 100 | **0.8999 ± 0.0003** | 0.9451 ± 0.0005 | **0.8901 ± 0.0004** | 0.8344 ± 0.0012 | **0.9301 ± 0.0003** |
| 200 | **0.9076 ± 0.0008** | 0.9517 ± 0.0021 | **0.8991 ± 0.0015** | **0.8487 ± 0.0014** | **0.9309 ± 0.0001** |
| 400 (all EN) | **0.9157 ± 0.0012** | **0.9613 ± 0.0020** | **0.9031 ± 0.0003** | **0.8679 ± 0.0023** | **0.9305 ± 0.0011** |
| `readability` (no training) | 0.8826 | 0.9545 | 0.8401 | 0.8412 | 0.8946 |
| `trafilatura` (no training) | 0.8104 | 0.8812 | 0.8050 | 0.7275 | 0.8277 |

**Bold**: beats `readability` in that column. Rung 0 is the full-width `0.4.0` `mini` int8
checkpoint (`0.8539`; shipped low-rank zero-shot is `0.8516`).

</details>

<br>

> **Need a custom model or extraction policy?** If you want htmlsift tuned for your own page
> types, layouts, or pretraining pipeline without setting up labelling and training yourself,
> reach out on [LinkedIn](https://www.linkedin.com/in/aleksikoivu).

## When not to use it

- **Raw speed above all.** `mini` runs at ~42 pages/s per core (1 vCPU, Ryzen 5 3600);
  `resiliparse` is ~18× faster at markedly lower accuracy.
- **Tight memory.** `mini` holds ~80 MB after load (~235 MB worst-page peak on WMB `test545`), and
  a very large page can still grow with page length unless `max_bytes=` is set
  (see [Memory (`mini`)](#memory-mini)).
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
workers). Page size has no limit by default. On 1–2 GB machines, set `max_bytes=` (CLI
`--max-bytes N`) to reject oversized pages before parsing (raises `PageTooLarge`, a `ValueError`,
never truncates):

```python
ex.extract(html, max_bytes=2_000_000)
```

<details>
<summary><b>Memory details (per-page growth, mmap sharing, glibc release)</b></summary>

- **Fixed:** ~80 MB RSS after load on Linux (~235 MB worst-page peak on WMB `test545`); ~2.1 MB is
  the memory-mapped `int4` embedding table shared across worker processes running `mini`.
- **Per page:** memory scales with page size (parsing and rendering, plus ~1 KB per rendered
  line and ~1 KB per distinct token for inference). A typical 100–200 KB page adds a few MB; a
  90,000-line page adds ~230 MB.
- **Release:** inference memory is freed after each page, and on Linux (glibc) the heap is
  returned to the OS after large pages so one large page does not permanently bloat a worker.
- **Measurement:** `bytes` input is measured as given, `str` as UTF-8.

</details>

## Usage

```python
from htmlsift import Extractor

ex = Extractor()                     # defaults to "mini" (CPU-only, pure NumPy)
ex.extract(html)                     # -> str (plain text)
ex.extract(html, output="html")      # keep structure, links, images
ex.extract(html, output="markdown")  # clean markdown: [text](url), ![alt](src)
ex.extract(html, with_blocks=True)   # -> (blocks, probs), raw per-line scores
```

Module-level convenience (cached singleton):

```python
import htmlsift
htmlsift.extract(html)               # default mini
```

Using `base` (requires `pip install htmlsift[full]`; only `base` runs on GPU, asking `mini` for
a GPU raises):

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

<details>
<summary><b>Option details & HTML sanitization</b></summary>

- **Bytes and encodings:** Pass raw `bytes` (e.g. `response.content` or a WARC payload) rather
  than upstream-decoded `str` (`requests`' `response.text` guesses ISO-8859-1 when no charset
  header is set). Charset precedence: BOM → `encoding=` → `<meta charset>` → UTF-8 → `cp1252`.
  Unknown labels are skipped; undecodable bytes become `U+FFFD`.
- **Absolute links (`base_url`):** Resolves the page's first `<base href>` against `base_url` as
  a browser does. Without `base_url`, an absolute `<base href>` is used on its own; malformed
  links stay unchanged; ignored by `output="text"`.
- **Page title (`drop_title=True`):** Drops the first selected line when it comes from an
  `h1`–`h6` or `p` element whose full text is that line and matches `<title>` or `og:title`
  (case/punctuation ignored, similarity ≥ 0.8 against the whole title or a segment split at
  ` | `, ` - `, ` – `, ` : `). Applies to `text`, `html` and `markdown`; `with_blocks=True` is
  unchanged.
- **Repeated lines (`dedup=True`):** Drops any selected line ≥ 100 chars that repeats an earlier
  selected line, and any selected line repeating the selected line immediately before it
  (letters/digits only; case, punctuation and list/heading markers ignored). Non-adjacent short
  repeats ("Read more"), `<pre>` lines, and repeated table rows are always kept. Applies to
  `text`, `html` and `markdown`; `with_blocks=True` is unchanged.
- **Threshold (`threshold`):** Precision/recall dial over `[0, 1]` scores. Applies to `text`,
  `html`, `markdown`, and to the lines `drop_title` / `dedup` inspect; `with_blocks=True` returns
  all scores unthresholded:
  ```python
  blocks, probs = ex.extract(html, with_blocks=True)
  scored = "\n".join(b for b, p in zip(blocks, probs) if p > 0.5)
  ```
- **HTML / markdown cleanup:** Drops `script`, `style`, `title`, `meta`, `link`, `base`, SVG
  `<animate>`/`<set>`, `on*` handlers, and `srcdoc`. Links/sources outside `http`, `https`,
  `mailto`, `tel`, `ftp` (e.g. `javascript:`, `data:`, `sms:`) lose their target while keeping
  their text; relative links and `data:image/` in `<img src>` stay. This is basic cleanup, not a
  full security guarantee; run a sanitizer such as [nh3](https://github.com/messense/nh3) before
  inserting output into a web page.

</details>

## Command line

```bash
htmlsift extract page.html                          # main content of one page
htmlsift extract page.html --output markdown --base-url https://example.com/page
curl -s https://example.com/a | htmlsift extract - --base-url https://example.com/a
htmlsift extract "crawl/*.html" > out.jsonl         # one JSON record per file
htmlsift extract "crawl/**/*.html" --mode base --device cuda > out.jsonl
htmlsift --version                                  # htmlsift, Python and backend versions
```

One file or `-` (stdin) prints the extracted content directly. Multiple files or a glob emit one
JSON line per file (`{"path": ..., "content": ...}` or `{"path": ..., "error": ...}`), continuing
on errors and exiting with `1` at the end. Use `--jsonl` in scripts (bash expands unquoted
`*.html` before htmlsift sees it; quoted globs are expanded by htmlsift with `**` recursion).

| flag | |
|---|---|
| `--output text\|html\|markdown` | as `output=` above (default `text`) |
| `--mode mini\|base`, `--device` | model and torch device, as for `Extractor` |
| `--base-url URL` | make links absolute; applies to every input |
| `--encoding ENC` | charset of the input bytes; applies to every input |
| `--drop-title` | leave out the leading page title, as `drop_title=True` |
| `--dedup` | leave out repeated lines, as `dedup=True` |
| `--threshold T` | keep lines scored above `T`, as `threshold=` (default `0.5`) |
| `--max-bytes N` | fail a page over `N` bytes, as `max_bytes=` (default no limit) |
| `--jsonl` | always print JSON records |

Files are read as bytes and output as UTF-8. Exit codes: `0` ok, `1` file or model failure, `2`
usage error. In Windows PowerShell 5.1, `>` re-encodes stdout; redirect from bash, cmd, or
PowerShell 7 instead.

## Concept

<details>
<summary><b>How it works</b></summary>

### Line level labeling
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/concept-dark.svg">
  <img alt="htmlsift labels rendered lines, not DOM elements" src="docs/assets/concept.svg">
</picture>

Most extractors decide keep-or-drop on HTML *elements*. htmlsift first renders the page to
markdown *lines*, then decides keep-or-drop on each line. The trade-off is in the figure above:
a line-based ceiling sits below the element-level gold ceiling, but there are far fewer units
to classify per page.

### HTML signals

- **Where it sits**: in the DOM (tag, nesting depth, whether it's inside a link).
- **What it says**: a multilingual embedding of the line's tokens.
- **The whole-page context**: repeated boilerplate only stands out in contrast to the rest
  of the page, so every line is judged against all the others by a BiGRU.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/signals-dark.svg">
  <img alt="The three signals, and which model tier carries each" src="docs/assets/signals.svg">
</picture>

Heuristic extractors carry the first one and a half of these; an LLM carries all three but
pays to generate the page token by token. htmlsift carries all three in one pass, and outputs
predictions without needing a decoder.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <img alt="One pass over the page: base vs mini" src="docs/assets/architecture.svg">
</picture>

Both tiers share the render, the per-line pooling, and the BiGRU head. They differ only in the
text processing section:
- `mini` converts text to tokens and mean-pools them, with no internal attention, allowing fast
  CPU processing.
- `base` uses the first 10 layers of the Granite R2 311M encoder, designed for GPU runs.

</details>

<details>
<summary><b>Main content is a policy</b></summary>

htmlsift learns what counts as main content from its training labels. Because benchmarks
disagree on boundary cases (page titles, author bios, comment sections, related links), a
model fitted to one benchmark wins there and pays for it on the others. For example, fitting
`base` to WCXB lifts WCXB to 0.9209 while WMB drops to 0.8479 and DAnIEL to 0.8826.

`0.5.0` (and `0.4.0`) train on a benchmark-neutral web corpus instead of any single benchmark, which is why
it scores strongly zero-shot across both WMB and WCXB. When your own pipeline needs a specific
policy, fine-tuning on 50–100 labelled pages shifts the model to match it.

For more details, see [Main Content Is a Policy](https://koivualeksi.github.io/blog/main-content-is-a-policy/) and [htmlsift-research](https://github.com/koivualeksi/htmlsift-research).

</details>

<details>
<summary><b>Training and retraining</b></summary>

Most of the accuracy arrives in the first few hundred labelled pages. The model learns a
labelling policy quickly, so retraining on your own labels is cheap (see
[Adapt it to your own policy](#adapt-it-to-your-own-policy)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/data-efficiency-dark.svg">
  <img alt="Accuracy vs training-set size, three model arms" src="docs/assets/data-efficiency.svg">
</picture>

These models were trained in [htmlsift-research](https://github.com/koivualeksi/htmlsift-research).
To reproduce the benchmarks or retrain on your own data, see its `docs/REPRODUCE.md`.

</details>

<details>
<summary><b>Known limits</b></summary>

A standalone hero image that is its own block renders to no text line, so it can't be selected
today. Inline images inside a kept block are preserved in `html` and `markdown`.

`base_url` does not rewrite `srcset`, so responsive images in `html` output keep relative
candidates (`src` is rewritten; `markdown` uses only `src`).

</details>

## License

Apache-2.0. See [LICENSE](LICENSE).

Model weights are distributed from the Hugging Face Hub ([koivualeksi/htmlsift-release](https://huggingface.co/koivualeksi/htmlsift-release)),
also under Apache-2.0.

## References

- **WMB (WebMainBench).** ROUGE-5 and fine-grained main-content benchmark.
  Liu et al., *Dripper: Token-Efficient Main HTML Extraction with a Lightweight LM*.
  [arXiv:2511.23119](https://arxiv.org/abs/2511.23119) ·
  [repo](https://github.com/opendatalab/WebMainBench)
- **WCXB (Web Content Extraction Benchmark).** Foley, *WCXB: A Multi-Type Web Content Extraction
  Benchmark*. [arXiv:2605.21097](https://arxiv.org/abs/2605.21097) ·
  [repo](https://github.com/Murrough-Foley/web-content-extraction-benchmark)
- **DAnIEL.** Multilingual news corpus (Mutuvi et al.,
  [LREC 2020](https://aclanthology.org/2020.lrec-1.509/)); main-content scoring follows
  *Multilingual Evaluation of Main Content Extractors for Web Pages*, SIGIR 2025
  ([ACM](https://dl.acm.org/doi/10.1145/3726302.3730234)).
