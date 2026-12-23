"""Single-pass structure features (ABC + row fingerprint) for mini 0.5.0+.

Computes both the 33 legacy ABC features and the row-fingerprint features (path tag/class
hashes, neighbour DOM splits, record/list/twin/region structure, row shape) in one lazy
bottom-up/top-down DOM memo walk over render_tree's line_src. No second parse, no layout,
and no changes to core/features.py or core/render.py.
"""
import functools
import math
import re
import zlib

import numpy as np

from .features import _A_MASK, _CHAIN_BIT, _CHUNK_LUT, _LINK_BIT, TAG_VOCAB

STRUCT_PATH = 6
STRUCT_CLS_WORDS = 4
STRUCT_CLS_BUCKETS = 2048

STRUCT_TAGS = (
    "html", "body", "div", "span", "p", "a", "ul", "ol", "li", "dl", "dt", "dd",
    "table", "thead", "tbody", "tfoot", "tr", "td", "th", "caption",
    "h1", "h2", "h3", "h4", "h5", "h6", "header", "footer", "nav", "main", "aside",
    "article", "section", "form", "label", "input", "button", "select", "option",
    "textarea", "fieldset", "legend", "figure", "figcaption", "img", "picture",
    "blockquote", "pre", "code", "em", "strong", "b", "i", "u", "small", "sup", "sub",
    "time", "address", "details", "summary", "center", "font", "br", "hr", "iframe",
    "video", "audio", "noscript", "svg", "abbr", "cite", "q", "mark", "s", "del", "ins",
    "dialog", "menu", "template", "kbd", "var", "samp",
)
STRUCT_TAG_ID = {t: i + 2 for i, t in enumerate(STRUCT_TAGS)}     # 0 pad, 1 other
STRUCT_N_TAGS = len(STRUCT_TAGS) + 2

STRUCT_LANDMARKS = ("header", "nav", "main", "aside", "footer", "article", "form")
_LM_IDX = {lm: i for i, lm in enumerate(STRUCT_LANDMARKS)}
_LM_OTHER = len(STRUCT_LANDMARKS)
STRUCT_ROLE_LM = {
    "banner": "header", "navigation": "nav", "main": "main",
    "complementary": "aside", "contentinfo": "footer", "article": "article",
    "form": "form", "search": "form",
}
_ROLE_LM_IDX = {r: _LM_IDX[lm] for r, lm in STRUCT_ROLE_LM.items()}

STRUCT_NUM_NAMES = (
    "up_prev", "up_next", "edge_prev", "edge_next", "same_box_prev", "same_box_next",
    "has_rec", "item_rel", "first", "last", "log_items", "list_share", "log_twins",
    "has_twin", "log_rec_rows", "row_in_rec", "rec_up", "log_list_rows",
    "link_ratio", "digit_ratio", "punct_ratio", "upper_ratio", "pos", "log_chars",
    "log_words",
    *(f"region_{r}" for r in (*STRUCT_LANDMARKS, "other")),
)
STRUCT_NUM_DIM = len(STRUCT_NUM_NAMES)      # 33

_DIGITS_RE = re.compile(r"\d+")
_WORD_SPLIT_RE = re.compile(r"[\s_\-]+")
_MD_LEAD_RE = re.compile(r"^(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+|>\s*)+")
_MD_START = frozenset("#-*+>")
_PUNCT_STR = "!\"#$%&'()*+,-./:;<=>?@[\\]^`{|}~·•›»«|"
_DROP_DIGITS = str.maketrans("", "", "0123456789")
_PUNCT_RE = re.compile("[" + re.escape(_PUNCT_STR) + "]")
_ASCII_DIGIT_RE = re.compile(r"[0-9]")
_ASCII_UPPER_RE = re.compile(r"[A-Z]")
_LOG1P_LUT = tuple(math.log1p(i) for i in range(512))

# Tuple field indices for _StructTree nodes (avoids per-element dict allocation).
_DEPTH, _FULL, _PATH, _REG, _PAR, _REC, _AMASK, _A_ANC = range(8)


def strip_md(text):
    """Strip leading heading / list / quote markers off a rendered row."""
    # collect_struct strips both sides; extractor.py passes rstripped blocks to match training.
    if not text:
        return text
    c0 = text[0]
    if c0 in _MD_START or ("0" <= c0 <= "9") or not c0.isascii():
        return _MD_LEAD_RE.sub("", text).strip() or text.strip()
    return text.strip()


@functools.lru_cache(maxsize=65536)
def _hash_word(word):
    return 1 + zlib.crc32(word.encode("utf-8")) % (STRUCT_CLS_BUCKETS - 1)


def _strip_digits(s):
    return s.translate(_DROP_DIGITS) if s.isascii() else _DIGITS_RE.sub("", s)


@functools.lru_cache(maxsize=16384)
def _norm_class_cached(raw):
    s = _strip_digits(raw).lower()
    return " ".join(sorted(s.split()))


@functools.lru_cache(maxsize=16384)
def _words_cached(raw):
    cleaned = _strip_digits(raw).lower()
    ws = []
    hash_word = _hash_word
    for w in _WORD_SPLIT_RE.split(cleaned):
        if len(w) > 1:
            ws.append(hash_word(w))
            if len(ws) == STRUCT_CLS_WORDS:
                break
    return tuple(ws)


class _StructTree:
    """Lazy per-element DOM memo computing ABC chain masks/depth, nearest <a> ancestor,
    and row-fingerprint node info in one walk."""

    __slots__ = ("m", "kids")

    def __init__(self):
        self.m = {}
        self.kids = {}

    def info(self, e):
        m = self.m
        hit = m.get(e)
        if hit is not None:
            return hit
        stack = []
        while e is not None and type(e.tag) is str and e not in m:
            p = e.getparent()
            stack.append((e, p))
            e = p
        base = m.get(e) if e is not None else None
        make = self._make
        for nd, p_el in reversed(stack):
            base = make(nd, base, p_el)
            m[nd] = base
        return base

    def _make(self, e, par, p_el):
        tag = e.tag
        attrib = e.attrib
        par_reg = par[_REG] if par is not None else _LM_OTHER
        if attrib:
            c = attrib.get("class") or ""
            i = attrib.get("id") or ""
            sig = (tag, _norm_class_cached(c) if c else "")
            step = (STRUCT_TAG_ID.get(tag, 1),
                    _words_cached(f"{c} {i}" if i else c) if (c or i) else ())
            if par is not None and par_reg == _LM_OTHER:
                lm = _LM_IDX.get(tag)
                if lm is None:
                    role = attrib.get("role")
                    if role:
                        lm = _ROLE_LM_IDX.get(role.lower())
            else:
                lm = None
        else:
            sig = (tag, "")
            step = (STRUCT_TAG_ID.get(tag, 1), ())
            lm = _LM_IDX.get(tag) if (par is not None and par_reg == _LM_OTHER) else None
        abit = _CHAIN_BIT.get(tag, 0)
        if par is None:
            return (1, hash(sig), (step,), _LM_OTHER, None, None, abit,
                    e if tag == "a" else None)
        depth = par[_DEPTH] + 1
        full = hash((par[_FULL], sig))
        path = (par[_PATH] + (step,))[-STRUCT_PATH:]
        amask = par[_AMASK] | abit
        a_anc = e if tag == "a" else par[_A_ANC]
        # Outermost landmark ancestor-or-self, else _LM_OTHER.
        region = par_reg if par_reg != _LM_OTHER else (lm if lm is not None else _LM_OTHER)
        if len(p_el) < 2:
            rec = par[_REC]
        else:
            hit = self.kids.get(p_el)
            if hit is None:
                hit = self._kids(p_el)
            seen, idx = hit
            c_sig = seen[sig]
            rec = (e, p_el, idx[e], c_sig, depth) if c_sig >= 2 else par[_REC]
        return (depth, full, path, region, par, rec, amask, a_anc)

    def _kids(self, p_el):
        idx = {}
        seen = {}
        norm_class = _norm_class_cached
        for c in p_el:
            ct = c.tag
            if type(ct) is not str:
                continue
            cc = c.get("class")
            s = (ct, norm_class(cc) if cc else "")
            n_s = seen.get(s, 0)
            idx[c] = n_s
            seen[s] = n_s + 1
        hit = (seen, idx)
        self.kids[p_el] = hit
        return hit


def _lca(a, b):
    """Lowest common ancestor node tuple of two _StructTree infos."""
    while a[_DEPTH] > b[_DEPTH]:
        a = a[_PAR]
    while b[_DEPTH] > a[_DEPTH]:
        b = b[_PAR]
    while a is not b:
        a, b = a[_PAR], b[_PAR]
    return a


def collect_struct(lines, line_src):
    """Single-pass structure features aligned with non-empty rendered blocks.

    Returns (abc [n, 33] float32, num [n, 33] float32, tags [n, 6] int64,
    cls [n, 6, 4] int64). `abc` matches collect_features(lines, line_src, "ABC")
    (raw, not z-scored), and `(num, tags, cls)` is the row DOM fingerprint.
    """
    rows = [(ln, src) for ln, src in zip(lines, line_src, strict=True) if ln.strip()]
    n = len(rows)
    if not n:
        return (
            np.zeros((0, 33), dtype=np.float32),
            np.zeros((0, STRUCT_NUM_DIM), dtype=np.float32),
            np.zeros((0, STRUCT_PATH), dtype=np.int64),
            np.zeros((0, STRUCT_PATH, STRUCT_CLS_WORDS), dtype=np.int64),
        )

    tree = _StructTree()
    tree_m_get = tree.m.get
    tree_info = tree.info
    link_memo = {}

    anchors = [None] * n
    texts = [None] * n
    chars_sum = 0
    link_chars = [0] * n
    abc_amasks = [0] * n
    abc_depths = [0.0] * n
    abc_links = [0.0] * n
    abc_logs = [0.0] * n
    rec_key = [None] * n
    list_key = [None] * n
    full = [None] * n
    n_full = {}
    rec_rows = {}
    list_rows = {}
    list_chars = {}

    log1p = math.log1p
    log1p_lut = _LOG1P_LUT
    lut_n = len(log1p_lut)
    a_mask = _A_MASK
    link_bit = _LINK_BIT

    for i, (raw_ln, src) in enumerate(rows):
        t = strip_md(raw_ln.strip())
        texts[i] = t
        ch_len = len(t)
        chars_sum += ch_len
        rl = len(raw_ln)
        abc_logs[i] = log1p_lut[rl] if rl < lut_n else log1p(rl)

        a = None
        bmask = 0
        depth_sum = 0
        links = None
        for e in src:
            if e is None or type(e.tag) is not str:
                continue
            inf = tree_m_get(e)
            if inf is None:
                inf = tree_info(e)
            bmask |= inf[_AMASK]
            depth_sum += inf[_DEPTH]
            a = inf if a is None else (a if a is inf else _lca(a, inf))
            par = inf[_PAR]
            if par is not None:
                pa = par[_A_ANC]
                if pa is not None:
                    if links is None:
                        links = {pa}
                    else:
                        links.add(pa)
            if len(e):
                desc = e.iter("a")
                if links is None:
                    links = set(desc)
                else:
                    links.update(desc)
            elif e.tag == "a":
                if links is None:
                    links = {e}
                else:
                    links.add(e)

        n_src = len(src)
        abc_amasks[i] = bmask & a_mask
        abc_depths[i] = depth_sum / n_src if n_src else 0.0
        abc_links[i] = 1.0 if (bmask & link_bit) else 0.0

        if links:
            lc = 0
            for la in links:
                lv = link_memo.get(la)
                if lv is None:
                    lv = len(" ".join(la.text_content().split()))
                    link_memo[la] = lv
                lc += lv
            link_chars[i] = lc

        anchors[i] = a
        if a is not None:
            f = a[_FULL]
            full[i] = f
            n_full[f] = n_full.get(f, 0) + 1
            rec = a[_REC]
            if rec is not None:
                # Element lifetimes are pinned by tree.m for this call.
                rk = id(rec[0])
                lk = id(rec[1])
                rec_key[i] = rk
                list_key[i] = lk
                rec_rows[rk] = rec_rows.get(rk, 0) + 1
                list_rows[lk] = list_rows.get(lk, 0) + 1
                list_chars[lk] = list_chars.get(lk, 0.0) + ch_len

    # Assemble raw ABC [n, 33] float32.
    abc = np.empty((n, 33), dtype=np.float32)
    m_arr = np.asarray(abc_amasks, dtype=np.int32)
    n_a = len(TAG_VOCAB)
    for lo in range(0, n_a, 10):
        hi = min(lo + 10, n_a)
        abc[:, lo:hi] = _CHUNK_LUT[(m_arr >> lo) & 0x3FF, :hi - lo]
    abc[:, 30] = abc_depths
    abc[:, 31] = abc_links
    abc[:, 32] = abc_logs

    total = float(chars_sum) if chars_sum > 1 else 1.0
    n_denom = n - 1 if n > 1 else 1
    rec_seen = {}

    num = np.zeros((n, STRUCT_NUM_DIM), dtype=np.float32)
    tags = np.zeros((n, STRUCT_PATH), dtype=np.int64)
    cls = np.zeros((n, STRUCT_PATH, STRUCT_CLS_WORDS), dtype=np.int64)
    num_mv = memoryview(num)
    tags_mv = memoryview(tags)
    cls_mv = memoryview(cls.reshape(n, STRUCT_PATH * STRUCT_CLS_WORDS))

    w_stride = STRUCT_CLS_WORDS
    pf = _PUNCT_RE.findall
    adf = _ASCII_DIGIT_RE.findall
    auf = _ASCII_UPPER_RE.findall

    prev_lca_d = -1
    for i in range(n):
        a = anchors[i]
        if a is None:
            prev_lca_d = -1
            continue
        text = texts[i]

        # A: path tags + hashed class/id words (right-aligned to STRUCT_PATH)
        path = a[_PATH]
        p_off = STRUCT_PATH - len(path)
        for k, (tid, ws) in enumerate(path):
            pk = p_off + k
            tags_mv[i, pk] = tid
            if ws:
                base_c = pk * w_stride
                for wi, hv in enumerate(ws):
                    cls_mv[i, base_c + wi] = hv

        # B: neighbour splits (reuse LCA depth across (i, i+1))
        a_depth = a[_DEPTH]
        if prev_lca_d >= 0:
            up = a_depth - prev_lca_d
            num_mv[i, 0] = log1p_lut[up] if up < lut_n else log1p(up)
            if up <= 1:
                num_mv[i, 4] = 1.0
        else:
            num_mv[i, 2] = 1.0
        if i + 1 < n:
            next_a = anchors[i + 1]
            if next_a is not None:
                d_lca = a_depth if a is next_a else _lca(a, next_a)[_DEPTH]
                prev_lca_d = d_lca
                up = a_depth - d_lca
                num_mv[i, 1] = log1p_lut[up] if up < lut_n else log1p(up)
                if up <= 1:
                    num_mv[i, 5] = 1.0
            else:
                prev_lca_d = -1
                num_mv[i, 3] = 1.0
        else:
            num_mv[i, 3] = 1.0

        # C: record / list / twin / region
        rec = a[_REC]
        if rec is not None:
            _, _, k_rec, items, rdepth = rec
            rk = rec_key[i]
            lk = list_key[i]
            rr = rec_rows[rk]
            seen_r = rec_seen.get(rk, 0)
            rec_seen[rk] = seen_r + 1
            num_mv[i, 6] = 1.0
            num_mv[i, 7] = k_rec / (items - 1)
            if k_rec == 0:
                num_mv[i, 8] = 1.0
            if k_rec == items - 1:
                num_mv[i, 9] = 1.0
            num_mv[i, 10] = log1p_lut[items] if items < lut_n else log1p(items)
            num_mv[i, 11] = list_chars[lk] / total
            num_mv[i, 14] = log1p_lut[rr] if rr < lut_n else log1p(rr)
            if rr > 1:
                num_mv[i, 15] = seen_r / (rr - 1)
            dr = a_depth - rdepth
            num_mv[i, 16] = log1p_lut[dr] if dr < lut_n else log1p(dr)
            lr = list_rows[lk]
            num_mv[i, 17] = log1p_lut[lr] if lr < lut_n else log1p(lr)

        tw = n_full[full[i]] - 1
        num_mv[i, 12] = log1p_lut[tw] if tw < lut_n else log1p(tw)
        if tw > 0:
            num_mv[i, 13] = 1.0

        # D: shape
        tlen = len(text)
        denom = tlen if tlen > 1 else 1
        lc_val = link_chars[i] / denom
        num_mv[i, 18] = lc_val if lc_val < 1.0 else 1.0
        num_mv[i, 20] = len(pf(text)) / denom
        if text.isascii():
            num_mv[i, 19] = len(adf(text)) / denom
            num_mv[i, 21] = len(auf(text)) / denom
        else:
            num_mv[i, 19] = sum(ch.isdigit() for ch in text) / denom
            num_mv[i, 21] = sum(ch.isupper() for ch in text) / denom
        num_mv[i, 22] = i / n_denom
        num_mv[i, 23] = log1p_lut[tlen] if tlen < lut_n else log1p(tlen)
        nw = len(text.split())
        num_mv[i, 24] = log1p_lut[nw] if nw < lut_n else log1p(nw)
        num_mv[i, 25 + a[_REG]] = 1.0

    return abc, num, tags, cls
