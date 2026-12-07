"""The public extractor: HTML in, main content out. Holds a lazily-loaded Model and
runs one pipeline per call -- parse, render to lines, score each line, keep the lines
over threshold, serialize. Mirrors the research inference front-end (render_blocks +
prep_page + threshold); no sanitize step before rendering.
"""
import math
import numbers
import unicodedata

import numpy as np
from lxml import etree
from lxml import html as lxml_html

from ._decode import prepare_input
from ._links import effective_base, make_absolute
from ._sanitize import sanitize
from ._title import find_title, norm
from .core.prep_page import prep_page
from .core.prune import prune
from .core.render import parse, render_tree
from .loader import load_model

THRESHOLD = 0.5
DEDUP_CHARS = 100
_OUTPUTS = ("text", "html", "markdown")
_INVISIBLE = frozenset({"Cc", "Cf", "Zs", "Zl", "Zp"})
_FILLERS = frozenset("ᅟᅠㅤﾠ⠀")


def _visible(line):
    """True if the line has a character that renders as a glyph."""
    return any(c not in _FILLERS and unicodedata.category(c) not in _INVISIBLE for c in line)


def _check_threshold(threshold):
    """threshold as a float; TypeError unless a real number, ValueError outside [0, 1]."""
    if isinstance(threshold, bool) or not isinstance(threshold, numbers.Real):
        raise TypeError(f"threshold must be a number, not {type(threshold).__name__}")
    threshold = float(threshold)
    if math.isnan(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be between 0 and 1, got {threshold}")
    return threshold


class PageTooLarge(ValueError):
    """The page is over max_bytes. .size and .max_bytes are in bytes."""

    def __init__(self, size, max_bytes):
        super().__init__(size, max_bytes)
        self.size, self.max_bytes = size, max_bytes

    def __str__(self):
        return f"page is {self.size:,} bytes, over max_bytes={self.max_bytes:,}"


def _check_max_bytes(max_bytes):
    """max_bytes as an int or None; TypeError unless an integer, ValueError below 1."""
    if max_bytes is None:
        return None
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, numbers.Integral):
        raise TypeError(f"max_bytes must be an integer or None, not {type(max_bytes).__name__}")
    if max_bytes < 1:
        raise ValueError(f"max_bytes must be at least 1, got {max_bytes}")
    return int(max_bytes)


def _page_bytes(html):
    """Size of a str or bytes page in bytes: bytes as given, str as UTF-8."""
    if isinstance(html, str) and not html.isascii():
        return len(html.encode("utf-8"))
    return len(html)


def _plain_text(root, block_line, n_lines, probs, threshold=THRESHOLD):
    """The selected blocks as plain text, from a marker-free render of the same tree."""
    sel = [i for i, p in zip(block_line, probs, strict=True) if p > threshold]
    if not sel:
        return ""
    plain, _ = render_tree(root, plain=True)
    if len(plain) != n_lines:
        raise RuntimeError(f"plain render has {len(plain)} lines, model render {n_lines}")
    return "\n".join(s for s in (plain[i].rstrip() for i in sel) if _visible(s))


def _drop_title(root, blocks, block_src, probs, threshold=THRESHOLD):
    """probs with the first selected block with text deselected if it is the page
    title, else probs unchanged."""
    for k in np.flatnonzero(probs > threshold):
        if not _visible(blocks[k]) or not norm(blocks[k]):
            continue
        if find_title(root, k, blocks[k], block_src) is not None:
            probs = probs.copy()
            probs[k] = 0.0
        return probs
    return probs


def _is_row(pieces):
    """True if the line is a data-table row."""
    return any(p[1] == "whole" and p[0].tag == "tr" for p in pieces)


def _dedup(blocks, block_pieces, probs, threshold=THRESHOLD):
    """probs with repeats deselected, lines compared after norm(): a selected line that
    repeats an earlier selected one of DEDUP_CHARS or more, or the selected line with text
    just before it. Lines with no letters or digits are passed over. Lines in a pre are
    left alone and end a run; a data-table row is never dropped as a repeat of the line
    before it, and no line as a repeat of a row."""
    probs, seen, prev = probs.copy(), set(), None
    for k in np.flatnonzero(probs > threshold):
        pieces = block_pieces[k]
        if any(p[1] == "pre" for p in pieces):
            prev = None
            continue
        key = norm(blocks[k])
        if not key:
            continue
        row = _is_row(pieces)
        if (key == prev and not row) or (len(key) >= DEDUP_CHARS and key in seen):
            probs[k] = 0.0
        if len(key) >= DEDUP_CHARS:
            seen.add(key)
        prev = None if row else key
    return probs


class Extractor:
    """Main-content extractor for one mode. The model loads on the first extract() call
    and is reused, so create one Extractor and call it many times."""

    def __init__(self, mode="mini", *, bundle_dir=None, threads=None, device=None):
        self.mode = mode
        self._bundle_dir = bundle_dir
        self._threads = threads
        self._device = device
        self._model = None

    @property
    def model(self):
        if self._model is None:
            self._model = load_model(self.mode, bundle_dir=self._bundle_dir,
                                     threads=self._threads, device=self._device)
        return self._model

    def extract(self, html, output="text", with_blocks=False, *, encoding=None, base_url=None,
                drop_title=False, dedup=False, threshold=THRESHOLD, max_bytes=None):
        """Extract main content from HTML, given as str or bytes.

        bytes are decoded by BOM, then encoding= (e.g. an HTTP or WARC charset), then the
        page's <meta> declaration, then utf-8 / cp1252. encoding= with str raises TypeError.
        output="text" joins the selected lines as plain text: no heading, emphasis, code,
        quote, rule or fence markers; list bullets and ordered numbers stay, and a table
        row is its non-empty cells joined by two spaces.
        output="html" prunes the DOM to the text of the selected lines (structure,
        links, images kept; a code block stays whole when any of its lines is selected) and
        serializes; output="markdown" renders that pruned DOM. Both drop scripts, styles,
        event handlers, srcdoc and links other than http(s), mailto, tel, ftp, relative
        and data:image in <img>. with_blocks=True
        returns (blocks, probs) -- every block and its probability, unthresholded.
        base_url= makes links absolute in html/markdown output; the page's first
        <base href> is resolved against it, or used alone if absolute.
        drop_title=True leaves out the first selected line when it is an h1-h6 or p that
        matches the page's <title> or og:title, in every output (not with_blocks).
        dedup=True leaves out each selected line of 100 or more characters that repeats an
        earlier selected line, and each selected line of any length that repeats the
        selected line just before it (case, punctuation and markers ignored), keeping the
        first copy, in every output (not with_blocks). Lines in a <pre> are never deduped,
        and table rows never as a repeat of the line before.
        threshold= keeps the lines whose probability is above it, 0 to 1: lower keeps more,
        higher keeps less. Only the default 0.5 is benchmarked; with_blocks ignores it.
        max_bytes= raises PageTooLarge (a ValueError) for a page over that many bytes --
        bytes as given, str as UTF-8 -- before it is parsed, with_blocks included; None
        (default) sets no limit."""
        if output not in _OUTPUTS:
            raise ValueError(f"unknown output {output!r}; expected 'text', 'html', or 'markdown'")
        if base_url is not None and not isinstance(base_url, str):
            raise TypeError(f"base_url must be str or None, not {type(base_url).__name__}")
        threshold = _check_threshold(threshold)
        max_bytes = _check_max_bytes(max_bytes)
        if max_bytes is not None and isinstance(html, (str, bytes)):
            size = _page_bytes(html)
            if size > max_bytes:
                raise PageTooLarge(size, max_bytes)
        (root, blocks, block_src, block_pieces, block_line, n_lines,
         probs) = self._predict(html, encoding)
        if with_blocks:
            return blocks, probs
        if drop_title:
            probs = _drop_title(root, blocks, block_src, probs, threshold)
        if dedup:
            probs = _dedup(blocks, block_pieces, probs, threshold)
        if output == "text":
            return _plain_text(root, block_line, n_lines, probs, threshold)
        selected = set(np.flatnonzero(probs > threshold).tolist())
        if not selected:
            return ""
        base = effective_base(root, base_url)
        prune(root, block_pieces, selected)
        if base:
            make_absolute(root, base)
        sanitize(root)
        if output == "html":
            return lxml_html.tostring(root, encoding="unicode")
        lines, _ = render_tree(root, links=True)
        return "\n".join(lines).strip("\n")

    def _predict(self, html, encoding=None):
        """html -> (root, blocks, block_src, block_pieces, block_line, n_lines, probs).
        blocks are the rstripped non-empty render lines; block_src[i] the DOM elements
        behind block i; block_pieces[i] the exact parts of them it holds; block_line[i] its
        index among the n_lines render lines. Empty page, or one that parses to no element
        -> (None, [], [], [], [], 0, empty array)."""
        empty = np.empty(0, dtype=np.float32)
        html = prepare_input(html, encoding)
        if not html or not html.strip():
            return None, [], [], [], [], 0, empty
        try:
            root = parse(html)
        except etree.ParserError:   # no elements: only comments, doctype, PIs, NULs
            return None, [], [], [], [], 0, empty
        lines, line_src, line_pieces = render_tree(root, pieces=True)
        blocks, block_src, block_pieces, block_line = [], [], [], []
        for i, (ln, src, pieces) in enumerate(zip(lines, line_src, line_pieces, strict=True)):
            if ln.strip():
                blocks.append(ln.rstrip())
                block_src.append(src)
                block_pieces.append(pieces)
                block_line.append(i)
        if not blocks:
            return root, [], [], [], [], len(lines), empty
        feats = self.model.features(lines, line_src)          # on RAW lines
        page = prep_page(self.model.tok, blocks, self.model.window,
                         cap=self.model.cap, feats=feats)
        return (root, blocks, block_src, block_pieces, block_line, len(lines),
                self.model.infer_fn(page))


_CACHE = {}


def extract(html, mode="mini", output="text", with_blocks=False, *, encoding=None,
            base_url=None, drop_title=False, dedup=False, threshold=THRESHOLD, max_bytes=None):
    """Module-level convenience: extract with a per-mode cached Extractor."""
    ex = _CACHE.get(mode)
    if ex is None:
        ex = _CACHE[mode] = Extractor(mode)
    return ex.extract(html, output=output, with_blocks=with_blocks, encoding=encoding,
                      base_url=base_url, drop_title=drop_title, dedup=dedup,
                      threshold=threshold, max_bytes=max_bytes)
