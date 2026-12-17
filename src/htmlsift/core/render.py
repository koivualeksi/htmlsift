"""
Readable-markdown renderer with block-level DOM provenance.

One walk of a parsed HTML tree emits markdown lines and, per line, the set of
source DOM elements that produced it (line_src). That provenance lets a caller
label or serialize each rendered line by its DOM origin with no marker injection,
no re-render, and no alignment step. The renderer is board-agnostic: it does not
sanitize and knows nothing of any benchmark's annotations.

Layout tables (page structure built from <table>) are flowed as ordinary blocks so
their regions stay independently labelable; data tables render as markdown tables.

    parse(html)             -> lxml tree
    render_tree(tree)       -> (lines, line_src)      # labeling / serialization
    render(html)            -> markdown text          # inference
"""

import re

from lxml import html as lxml_html

COLLAPSE_RE = re.compile(r"\s+")
SKIP_TAGS = {"head", "script", "style", "title", "meta", "link", "base"}
SIMPLE_BLOCK_TAGS = {"p", "div", "section", "article", "header", "footer", "main",
                     "aside", "figure", "figcaption", "fieldset"}
HEADING_TAGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
WRAP_TAGS = {"em": ("_", "_"), "i": ("_", "_"), "strong": ("**", "**"),
             "b": ("**", "**"), "code": ("`", "`"), "del": ("~~", "~~"),
             "s": ("~~", "~~"), "strike": ("~~", "~~")}
LIST_TAGS = {"ul", "ol"}
ROW_GROUP_TAGS = {"thead", "tbody", "tfoot"}

# A cell holding any of these is page-structure, not tabular data.
BLOCKISH_TAGS = (SIMPLE_BLOCK_TAGS | set(HEADING_TAGS) | LIST_TAGS |
                 {"table", "blockquote"})

# C0 control characters XML forbids (NUL aside), raw or as numeric character references.
_C0_PATTERN = (r"[\x01-\x08\x0b\x0c\x0e-\x1f]"
               r"|&#0*(?:[1-8]|1[124-9]|2[0-9]|3[01])(?![0-9]);?"
               r"|&#[xX]0*(?:[1-8bBcCeEfF]|1[0-9a-fA-F])(?![0-9a-fA-F]);?")
_C0 = re.compile(_C0_PATTERN)
_C0_BYTES = re.compile(_C0_PATTERN.encode())


def parse(html_str):
    """HTML string -> lxml tree. Removes the C0 control characters XML forbids (raw or
    as numeric references); libxml2 2.11 drops them, 2.14 keeps them. Bytes-encode when
    the string carries an encoding declaration, which lxml rejects on a str."""
    parser = lxml_html.HTMLParser(collect_ids=False, encoding="utf-8",
                                  remove_blank_text=True, remove_comments=True,
                                  remove_pis=True)
    if isinstance(html_str, str):
        html_str = _C0.sub("", html_str)
    else:
        html_str = _C0_BYTES.sub(b"", html_str)
    if isinstance(html_str, str) and (
            "<?xml" in html_str or "<meta charset" in html_str or "encoding=" in html_str):
        html_str = html_str.encode("utf-8")
    return lxml_html.fromstring(html_str, parser=parser)


def _direct_cells(el):
    """Cells of this table's own rows (not nested tables')."""
    def rows(node):
        for ch in node:
            t = ch.tag if isinstance(ch.tag, str) else ""
            if t in ROW_GROUP_TAGS:
                yield from rows(ch)
            elif t == "tr":
                yield ch
    return [c for tr in rows(el) for c in tr
            if isinstance(c.tag, str) and c.tag.lower() in ("td", "th")]


def _is_layout_table(el):
    """A <table> used for page layout, not data: no <th> in its OWN cells, and at
    least one own cell holds block-level content (a nested <table>, <div>, …).
    Checks own cells only — a nested data table with <th> must not mask an outer
    layout table."""
    cells = _direct_cells(el)
    if any(c.tag.lower() == "th" for c in cells):
        return False
    for c in cells:
        if any(isinstance(d.tag, str) and d.tag.lower() in BLOCKISH_TAGS
               for d in c.iterdescendants()):
            return True
    return False


def _cell_text(el):
    """Flatten a table cell (incl. any nested table) to one readable inline string,
    dropping script/style subtrees; source = the cell's elements."""
    parts, src = [], set()

    def rec(node):
        if isinstance(node.tag, str):
            if node.tag.lower() in SKIP_TAGS:
                return
            src.add(node)
        if node.text:
            parts.append(node.text)
        for c in node:
            rec(c)
            if c.tail:
                parts.append(c.tail)

    rec(el)
    txt = COLLAPSE_RE.sub(" ", "".join(parts)).strip().replace("|", "\\|")
    return txt, src


# Per-line bitflags recorded during rendering for lightweight output-side checks (e.g. dedup)
# without allocating full per-line piece sets when prune() is not needed.
FLAG_PRE = 1
FLAG_ROW = 2


class _Renderer:
    """Accumulates output lines and, per line, the set of source elements.

    When with_plain=True, emits marker-free plain lines in parallel in the same DOM walk
    so output="text" avoids a second traversal and plines stays aligned with lines by
    construction. When track_pieces=False, skips per-line piece sets needed only by prune()."""

    HR = "* * *"
    FENCE = "```"

    def __init__(self, render_hidden=False, links=False, *, with_plain=False, track_pieces=False):
        self.render_hidden = render_hidden
        self.links = links
        self.with_plain = with_plain
        self.track_pieces = track_pieces
        self.lines = []
        self.line_src = []
        self.line_flags = []
        self.line_pieces = [] if track_pieces else None
        self.plines = [] if with_plain else None
        self.buf = []
        self.buf_src = []
        self.buf_pieces = [] if track_pieces else None
        self.pbuf = [] if with_plain else None
        self.linepfx = ""
        self.plinepfx = ""
        self.pending = None
        self.ppending = None
        self.swallow = False
        self.keep_lead = False
        self.quote = 0
        self.list_stack = []

    def _qpfx(self):
        return "> " * self.quote

    def _heading_pfx(self, level):
        return "#" * level + " "

    def _row(self, texts):
        return "| " + " | ".join(texts) + " |"

    def _plain_row(self, texts):
        return "  ".join(t.replace("\\|", "|") for t in texts if t)

    def _sep(self, n):
        return "| " + " | ".join(["---"] * n) + " |"

    def _append(self, line, src, pieces=(), *, pline=None, flag=0):
        self.swallow = False
        if self.pending is not None:
            self.lines.append(self.pending); self.line_src.append(set())
            self.line_flags.append(0)
            if self.with_plain:
                self.plines.append(self.ppending)
                self.ppending = None
            if self.track_pieces:
                self.line_pieces.append(set())
            self.pending = None
        self.lines.append(line); self.line_src.append(src)
        self.line_flags.append(flag)
        if self.with_plain:
            self.plines.append(line if pline is None else pline)
        if self.track_pieces:
            self.line_pieces.append(set(pieces))

    def flush(self):
        if not self.buf:
            return
        src = {s for s in self.buf_src if s is not None}
        md = (self._qpfx() + self.linepfx + "".join(self.buf)).rstrip()
        pl = (self.plinepfx + "".join(self.pbuf)).rstrip() if self.with_plain else None
        self._append(md, src, self.buf_pieces if self.track_pieces else (), pline=pl)
        self.buf = []; self.buf_src = []; self.linepfx = ""
        if self.with_plain:
            self.pbuf = []; self.plinepfx = ""
        if self.track_pieces:
            self.buf_pieces = []

    def blank(self):
        self.flush()
        if not self.lines:
            return
        self.pending = self._qpfx().rstrip() if self.quote else ""
        if self.with_plain:
            self.ppending = ""

    def emit(self, line, src, pieces=(), *, pline=None, flag=0):
        """Emit a standalone line with an explicit source set."""
        self.flush()
        self._append(self._qpfx() + line, src if src else set(), pieces, pline=pline, flag=flag)

    def text(self, s, src, part):
        """part: "text" or "tail", which string of src s is."""
        if not s:
            return
        s = COLLAPSE_RE.sub(" ", s)
        if self.swallow:
            s = s.lstrip(" "); self.swallow = False
            if not s:
                return
        if not self.buf and not self.keep_lead:
            s = s.lstrip()
            if not s:
                return
        self.buf.append(s); self.buf_src.append(src)
        if self.track_pieces:
            self.buf_pieces.append((src, part))
        if self.with_plain:
            # Heading lead space: keep the chunk in pbuf so the line is still emitted.
            ps = s.lstrip() if (self.keep_lead and not self.plinepfx and not any(self.pbuf)) else s
            self.pbuf.append(ps)

    def raw(self, s, src, *, plain=None):
        self.buf.append(s); self.buf_src.append(src)
        if self.track_pieces:
            self.buf_pieces.append((src, "whole"))
        if self.with_plain:
            self.pbuf.append(s if plain is None else plain)

    def children(self, el):
        self.text(el.text, el, "text")
        for child in el:
            self.walk(child)

    def inner_keeping_lead(self, el):
        prev = self.keep_lead; self.keep_lead = True
        self.children(el); self.keep_lead = prev

    def walk(self, el):
        tag = el.tag
        if not isinstance(tag, str):
            return
        tag = tag.lower()
        style = el.get("style") or ""
        hidden = ("display: none" in style or "display:none" in style) and not self.render_hidden
        if tag in SKIP_TAGS or hidden:
            pass                              # skip subtree; tail still renders below
        elif tag == "br":
            self.flush()
        elif tag == "hr":
            self.blank()
            self.emit(self.HR, {el}, [(el, "whole")] if self.track_pieces else (), pline="")
            self.blank()
        elif tag in HEADING_TAGS:
            self.blank()
            self.linepfx = self._heading_pfx(HEADING_TAGS[tag])
            if self.with_plain:
                self.plinepfx = ""
            self.inner_keeping_lead(el)
            self.blank()
        elif tag in LIST_TAGS:
            self.list(el, tag)
        elif tag == "li":
            self.item(el)
        elif tag == "blockquote":
            self.blank(); self.quote += 1; self.children(el)
            self.flush(); self.quote -= 1; self.blank()
        elif tag == "pre":
            self.pre(el)
        elif tag == "table":
            self.table(el)
        elif tag == "dt":
            self.flush(); self.children(el); self.flush()
        elif tag == "option":                 # <select> options; own block each, else they glue
            self.flush(); self.children(el); self.flush()
        elif tag == "dd":
            self.flush(); self.linepfx = "    "
            if self.with_plain:
                self.plinepfx = "    "
            self.inner_keeping_lead(el); self.flush()
        elif tag in SIMPLE_BLOCK_TAGS:
            self.blank(); self.children(el); self.blank()
        elif tag in WRAP_TAGS:
            open_s, close_s = WRAP_TAGS[tag]
            if self.with_plain:
                inner, pinner = _sub_inline_both(el, self.render_hidden, self.links)
                if inner:
                    self.raw(open_s + inner + close_s, el, plain=pinner)
                else:
                    self.swallow = True
            else:
                inner = _sub_inline(el, self.render_hidden, self.links)
                if inner:
                    self.raw(open_s + inner + close_s, el)
                else:
                    self.swallow = True
        elif tag == "a" and self.links and el.get("href"):
            inner = _sub_inline(el, self.render_hidden, self.links)
            if inner:
                self.raw(f"[{inner}]({el.get('href')})", el)
        elif tag == "img" and self.links and el.get("src"):
            self.raw(f"![{el.get('alt', '')}]({el.get('src')})", el)
        else:
            self.children(el)                 # a, span, abbr, sectioning-inline, ...
        # el.tail is stored on el and survives pruning iff el is kept, so it is
        # el's provenance (not the parent's).
        self.text(el.tail, el, "tail")

    def list(self, el, kind):
        self.flush()
        try:
            start = int(el.get("start", "1"))
        except ValueError:
            start = 1
        self.list_stack.append([kind, start])
        self.text(el.text, el, "text")
        for child in el:
            ctag = child.tag if isinstance(child.tag, str) else ""
            if ctag.lower() == "li":
                self.item(child)
            else:
                self.walk(child)
        self.list_stack.pop()
        self.flush(); self.blank()

    def item(self, el):
        self.flush()
        depth = max(len(self.list_stack), 1)
        indent = "  " * (depth - 1)
        if self.list_stack and self.list_stack[-1][0] == "ol":
            n = self.list_stack[-1][1]; self.list_stack[-1][1] = n + 1
            pfx = f"{indent}{n}. "
        else:
            pfx = f"{indent}- "
        self.linepfx += pfx
        if self.with_plain:
            self.plinepfx += pfx
        self.children(el)
        self.flush()

    def pre(self, el):
        self.blank()
        self._append(self.FENCE, {el}, pline="")
        for j, line in enumerate(el.text_content().split("\n")):
            pieces = [(el, "pre", j)] if self.track_pieces else ()
            self._append(line, {el}, pieces, pline=line, flag=FLAG_PRE)
        self._append(self.FENCE, {el}, pline="")
        self.blank()

    def table(self, el):
        def rows(node):
            for child in node:
                ctag = child.tag if isinstance(child.tag, str) else ""
                if ctag in ROW_GROUP_TAGS:
                    yield from rows(child)
                elif ctag == "tr":
                    yield child
        if _is_layout_table(el):
            self.blank()
            for tr in rows(el):
                for c in tr:
                    if isinstance(c.tag, str) and c.tag.lower() in ("td", "th"):
                        self.blank(); self.children(c); self.blank()
            self.blank()
            return
        self.blank()
        first = True
        for tr in rows(el):
            cells = [c for c in tr if isinstance(c.tag, str)
                     and c.tag.lower() in ("td", "th")]
            if not cells:
                continue
            texts, src = [], {tr}
            for c in cells:
                t, s = _cell_text(c)
                texts.append(t); src |= s
            if not any(texts):                 # skip fully-empty rows
                continue
            pieces = [(tr, "whole")] if self.track_pieces else ()
            pline = self._plain_row(texts) if self.with_plain else None
            self.emit(self._row(texts), src, pieces, pline=pline, flag=FLAG_ROW)
            if first:
                self.emit(self._sep(len(cells)), src, pline="")
                first = False
        self.blank()


def _sub_inline(el, render_hidden=False, links=False):
    sub = _Renderer(render_hidden, links); sub.children(el); sub.flush()
    return " ".join(ln.strip() for ln in sub.lines if ln.strip())


def _sub_inline_both(el, render_hidden=False, links=False):
    sub = _Renderer(render_hidden, links, with_plain=True); sub.children(el); sub.flush()
    md = " ".join(ln.strip() for ln in sub.lines if ln.strip())
    plain = " ".join(ln.strip() for ln in sub.plines if ln.strip())
    return md, plain


def _render_extract(root, *, plain=False, pieces=False):
    """Single-pass render for Extractor: returns (lines, plines, line_src, line_pieces,
    line_flags), skipping plines or line_pieces when not requested."""
    r = _Renderer(with_plain=plain, track_pieces=pieces)
    r.walk(root); r.flush()
    return r.lines, r.plines, r.line_src, r.line_pieces, r.line_flags


def render_tree(root, render_hidden=False, links=False, plain=False, pieces=False):
    """Walk a parsed tree -> (lines, line_src). line_src[i] is the set of source
    DOM elements that produced line i (empty for structural separators).

    pieces=True also returns line_pieces: per line, the exact parts it holds --
    (el, "text"), (el, "tail"), (el, "whole") for a unit rendered in one go (wrap tag,
    hr, data-table row) or (el, "pre", j) for content line j of a pre. Fences, table
    separator rows and blank lines hold none.

    render_hidden keeps display:none subtrees instead of skipping them. Default
    off — a reference built by a pruner that also skips display:none stays
    symmetric with the render. A reference captured from a hydrated DOM sets it
    on, so hydration-hidden main content is rendered.

    links=True renders <a>/<img> as markdown ([text](href), ![alt](src)) -- an
    output-only mode. The model-input render keeps links=False (link-flattened) so
    training still matches; only serialization sets links=True.

    plain=True renders the same lines without markdown markers (headings, emphasis,
    code, quotes, rules, fences, table pipes and separator rows) -- output-only, like
    links."""
    r = _Renderer(render_hidden, links, with_plain=plain, track_pieces=pieces)
    r.walk(root); r.flush()
    out = r.plines if plain else r.lines
    if pieces:
        return out, r.line_src, r.line_pieces
    return out, r.line_src


def render(html_str, render_hidden=False, links=False, plain=False):
    """HTML string -> readable markdown text (inference; provenance discarded).
    Does not sanitize — a caller that needs it sanitizes the tree first."""
    if not html_str or not html_str.strip():
        return ""
    lines, _ = render_tree(parse(html_str), render_hidden, links, plain)
    return "\n".join(lines) + "\n"
