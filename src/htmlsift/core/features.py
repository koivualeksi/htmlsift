"""Structural block features for the table-embedding arm (mini): the signal a
mean-pooled bag of token embeddings cannot carry, and nothing the rendered text
already shows.

Computed from render_tree's line_src (the DOM elements behind each block) -- no
second parse, no marker injection, no change to the renderer. Booleans for
presence; only the two genuine scalars (depth, log_chars) are z-scored, using the
stats shipped in the model bundle.

A column earns its place under one rule: it is absent from the tokenized block text
AND not recoverable by the BiGRU. Tag structure is flattened by markdown, and any
marker that survives is diluted by the per-block mean-pool; DOM depth and
link-ancestry never appear in the rendered text at all (the renderer prints an <a>
as bare text); block length is destroyed the moment the tokens are averaged.

This module is the feature manifest: column order and the group map live here and
nowhere else.
"""

import math

import numpy as np

# Group A -- ancestor-or-self tag presence, 30 booleans. Semantic containers that
# markdown flattens away, plus block tags whose surviving text marker the mean-pool
# dilutes.
TAG_VOCAB = [
    "main", "article", "section", "nav", "header", "footer", "aside",
    "h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "ul", "ol", "dl",
    "table", "tr", "td", "th", "blockquote", "pre", "code",
    "figure", "figcaption", "form", "button", "div",
]

GROUPS = {
    "A": [f"tag_{t}" for t in TAG_VOCAB],   # ancestor/self tag presence (boolean)
    "B": ["depth", "has_link"],             # DOM nesting depth (scalar); an <a> ancestor (boolean)
    "C": ["log_chars"],                     # block length -- what the mean-pool averages away
}

FEATURE_NAMES = [name for g in ("A", "B", "C") for name in GROUPS[g]]

# The only unbounded columns; z-scored with the bundle's stats. Booleans and
# already-bounded columns stay raw.
ZSCORE_COLS = ["depth", "log_chars"]

_ORDER = ("A", "B", "C")
_TAG_BIT = {t: 1 << i for i, t in enumerate(TAG_VOCAB)}
_LINK_BIT = 1 << len(TAG_VOCAB)      # bit 30: <a> ancestor (Group B has_link)
_A_MASK = _LINK_BIT - 1              # bits 0..29: Group A tag presence
_CHAIN_BIT = {**_TAG_BIT, "a": _LINK_BIT}
_CHUNK_LUT = ((np.arange(1024)[:, None] >> np.arange(10)) & 1).astype(np.float32)


def collect_features(lines, line_src, groups=_ORDER):
    """(lines, line_src) from render_tree -> [n_blocks, K] float32, one row per
    non-empty line (the block unit). Columns are the requested groups in manifest
    order; only those groups are computed, so a text-only arm passes groups=() and
    pays nothing. The ancestor chain of each element is cached and shared across
    blocks (below)."""
    need_a = "A" in groups
    need_b = "B" in groups
    need_c = "C" in groups
    n_a = len(TAG_VOCAB) if need_a else 0
    b_off = n_a
    c_off = b_off + (2 if need_b else 0)
    n_cols = c_off + (1 if need_c else 0)
    blocks = [(ln, src) for ln, src in zip(lines, line_src, strict=True) if ln.strip()]
    n = len(blocks)
    if not n or n_cols == 0:
        return np.zeros((n, n_cols), dtype=np.float32)

    # element -> (31-bit mask, depth) for its ancestor-or-self chain, computed once
    # and reused. Bits 0..29 track TAG_VOCAB (Group A) and bit 30 tracks <a> (Group B
    # has_link). Every block re-reaches the same container chain to root, so caching
    # collapses that repetition: the walk stops at the first cached ancestor.
    # Keyed by the element object -- the cache holds the reference, which keeps the
    # lxml proxy (and thus its identity) stable for the call.
    chain = {}
    chain_get = chain.get
    tag_bit = _CHAIN_BIT.get
    amasks = [] if need_a else None
    depths = [] if need_b else None
    links = [] if need_b else None
    logs = [] if need_c else None

    for text, src in blocks:
        if need_a or need_b:
            bmask = depth_sum = 0
            for e in src:
                hit = chain_get(e)
                if hit is None:
                    if e is None or not isinstance(e.tag, str):
                        em, ed = 0, 0
                    else:
                        stack = [e]
                        node = e.getparent()
                        hit = None
                        while node is not None and isinstance(node.tag, str):
                            hit = chain_get(node)
                            if hit is not None:
                                break
                            stack.append(node)
                            node = node.getparent()
                        em, ed = hit if hit is not None else (0, 0)
                        for nd in reversed(stack):   # fold from cached base to e
                            em |= tag_bit(nd.tag, 0)
                            ed += 1
                            chain[nd] = (em, ed)
                else:
                    em, ed = hit
                bmask |= em
                depth_sum += ed
            if need_a:
                amasks.append(bmask & _A_MASK)
            if need_b:
                n_src = len(src)
                depths.append(depth_sum / n_src if n_src else 0.0)
                links.append(1.0 if (bmask & _LINK_BIT) else 0.0)
        if need_c:
            logs.append(math.log1p(len(text)))

    out = np.empty((n, n_cols), dtype=np.float32)
    if need_a:
        m = np.array(amasks, dtype=np.int32)
        for lo in range(0, n_a, 10):
            hi = min(lo + 10, n_a)
            out[:, lo:hi] = _CHUNK_LUT[(m >> lo) & 0x3FF, :hi - lo]
    if need_b:
        out[:, b_off] = depths
        out[:, b_off + 1] = links
    if need_c:
        out[:, c_off] = logs
    return out


def feature_dim(groups):
    """Number of feature columns a group selection produces (None/"" -> 0). Sizes
    the head's d_in without hardcoding K."""
    return sum(len(GROUPS[g]) for g in _ORDER if groups and g in groups)


def _zscore_idx(groups):
    """Column positions of the unbounded scalars (ZSCORE_COLS) within a group
    selection's layout -- lets the loader pair the bundle's mean/std with the right
    columns for a given feats group."""
    cols = [c for g in _ORDER if g in groups for c in GROUPS[g]]
    return [i for i, c in enumerate(cols) if c in ZSCORE_COLS]


def apply_zscore(fa, stats):
    """A copy of a page's [n_blocks, K] array with the z-scored columns normalized by
    the bundle's (idx, mean, std) stats; booleans and bounded columns untouched."""
    idx, mean, std = stats
    out = fa.copy()
    out[:, idx] = (out[:, idx] - mean) / std
    return out
