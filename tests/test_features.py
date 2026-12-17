"""features unit tests (no bundle): structural feature extraction from a rendered tree,
column-count/z-score index math, and z-score application."""
import math

import numpy as np
import pytest
from lxml import etree

from htmlsift.core.features import (
    GROUPS,
    TAG_VOCAB,
    _zscore_idx,
    apply_zscore,
    collect_features,
    feature_dim,
)
from htmlsift.core.render import parse, render_tree

HTML = "<main><p>Plain text here</p><p>See <a href='/x'>the link</a></p></main>"


def test_collect_features_shape_and_has_link():
    lines, line_src = render_tree(parse(HTML))
    fa = collect_features(lines, line_src, "ABC")
    cols = [c for g in ("A", "B", "C") for c in GROUPS[g]]
    assert fa.shape == (2, feature_dim("ABC"))          # two blocks x 33 columns
    hl, tp = cols.index("has_link"), cols.index("tag_p")
    assert fa[0, hl] == 0.0 and fa[1, hl] == 1.0        # link only in the second block
    assert fa[0, tp] == 1.0 and fa[1, tp] == 1.0        # both are <p>


def test_collect_features_group_subsets_and_order():
    lines, line_src = render_tree(parse(HTML))
    full = collect_features(lines, line_src, "ABC")
    n_a = len(TAG_VOCAB)
    # Unordered group string still follows manifest order (A, B, C)
    assert np.array_equal(collect_features(lines, line_src, "CBA"), full)
    # Single groups and pairs match the exact columns of "ABC" (no <a> bleed into A)
    assert np.array_equal(collect_features(lines, line_src, "A"), full[:, :n_a])
    assert np.array_equal(collect_features(lines, line_src, "B"), full[:, n_a:n_a + 2])
    assert np.array_equal(collect_features(lines, line_src, "C"), full[:, n_a + 2:])
    assert np.array_equal(collect_features(lines, line_src, "AB"), full[:, :n_a + 2])
    assert np.array_equal(
        collect_features(lines, line_src, "AC"),
        np.concatenate([full[:, :n_a], full[:, n_a + 2:]], axis=1),
    )
    assert np.array_equal(collect_features(lines, line_src, "BC"), full[:, n_a:])
    # Empty groups -> [n_blocks, 0] float32
    empty = collect_features(lines, line_src, ())
    assert empty.shape == (2, 0) and empty.dtype == np.float32


def test_collect_features_edge_cases():
    # Empty / whitespace-only lines -> [0, K] float32
    out = collect_features(["", "   \t "], [set(), set()], "ABC")
    assert out.shape == (0, feature_dim("ABC")) and out.dtype == np.float32

    # Empty src set and non-element (Comment) node both produce zero tags/depth/link
    comment = etree.Comment("x")
    out = collect_features(["plain", "commented"], [set(), {comment}], "ABC")
    assert out.shape == (2, feature_dim("ABC"))
    assert np.all(out[:, :-1] == 0.0)
    assert out[0, -1] == pytest.approx(math.log1p(len("plain")))
    assert out[1, -1] == pytest.approx(math.log1p(len("commented")))

    # Length mismatch raises ValueError (strict=True)
    with pytest.raises(ValueError):
        collect_features(["a", "b"], [set()], "ABC")


def test_collect_features_multi_source_union_and_avg_depth():
    root = parse(
        "<article><div><p>one</p></div>"
        "<blockquote><section><a href='/'>two</a></section></blockquote></article>"
    )
    p_el = root.xpath(".//p")[0]
    a_el = root.xpath(".//a")[0]
    # Single block backed by two elements at different depths (html>body>article>div>p = 5,
    # html>body>article>blockquote>section>a = 6 -> mean 5.5) and a second block reusing p_el
    fa = collect_features(["merged", "cached"], [{p_el, a_el}, {p_el}], "ABC")
    cols = [c for g in ("A", "B", "C") for c in GROUPS[g]]
    assert fa[0, cols.index("tag_div")] == 1.0
    assert fa[0, cols.index("tag_p")] == 1.0
    assert fa[0, cols.index("tag_blockquote")] == 1.0
    assert fa[0, cols.index("tag_section")] == 1.0
    assert fa[0, cols.index("tag_article")] == 1.0
    assert fa[0, cols.index("has_link")] == 1.0
    assert fa[0, cols.index("depth")] == pytest.approx(5.5)
    # Second block only has p_el: no blockquote/section, no link
    assert fa[1, cols.index("tag_blockquote")] == 0.0
    assert fa[1, cols.index("tag_section")] == 0.0
    assert fa[1, cols.index("has_link")] == 0.0
    assert fa[1, cols.index("tag_p")] == 1.0
    assert fa[1, cols.index("depth")] == pytest.approx(5.0)


def test_feature_dim():
    assert feature_dim("ABC") == 33
    assert feature_dim("BC") == 3
    assert feature_dim(None) == 0 and feature_dim("") == 0


def test_zscore_idx_matches_layout():
    cols = [c for g in ("A", "B", "C") for c in GROUPS[g]]
    assert _zscore_idx("ABC") == [cols.index("depth"), cols.index("log_chars")]
    assert _zscore_idx("C") == [0]


def test_apply_zscore_normalizes_only_named_columns_and_copies():
    fa = np.array([[1.0, 5.0, 2.0]], dtype=np.float32)
    stats = ([0, 2], np.array([1.0, 2.0], np.float32), np.array([2.0, 4.0], np.float32))
    out = apply_zscore(fa, stats)
    assert out.tolist() == [[0.0, 5.0, 0.0]]            # cols 0,2 normalized; col 1 untouched
    assert fa.tolist() == [[1.0, 5.0, 2.0]]             # input not mutated
