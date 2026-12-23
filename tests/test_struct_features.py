"""Unit tests for single-pass structure features (core/struct_features.py)."""
import numpy as np
import pytest
from lxml import etree

from htmlsift.core.features import collect_features
from htmlsift.core.render import parse, render_tree
from htmlsift.core.struct_features import (
    STRUCT_CLS_WORDS,
    STRUCT_NUM_DIM,
    STRUCT_NUM_NAMES,
    STRUCT_PATH,
    collect_struct,
    strip_md,
)


def test_collect_struct_matches_abc_and_outermost_landmark():
    html = (
        "<main><article>"
        "<p>Main body 2026! Caf\u00e9 \u00b2 \u2124</p>"
        "<aside class='card card-1' id='rel-box'>"
        "<ul>"
        "<li class='item'><a href='/1'>First</a> and <a href='/2'>Second</a></li>"
        "<li class='item'><b><a href='/3'>Third link</a></b></li>"
        "</ul>"
        "</aside>"
        "</article></main>"
    )
    lines, line_src = render_tree(parse(html))
    abc_ref = collect_features(lines, line_src, "ABC")
    abc, num, tags, cls = collect_struct(lines, line_src)
    assert np.array_equal(abc, abc_ref)
    assert num.shape == (3, STRUCT_NUM_DIM) and num.dtype == np.float32
    assert tags.shape == (3, STRUCT_PATH) and tags.dtype == np.int64
    assert cls.shape == (3, STRUCT_PATH, STRUCT_CLS_WORDS) and cls.dtype == np.int64

    idx = {name: i for i, name in enumerate(STRUCT_NUM_NAMES)}
    # Outermost landmark (<main>) wins for all rows inside it
    assert np.all(num[:, idx["region_main"]] == 1.0)
    assert np.all(num[:, idx["region_aside"]] == 0.0)
    # Non-ASCII digit (²) and uncased uppercase (ℤ) match Python str.isdigit/isupper
    p_text = strip_md([ln.strip() for ln in lines if ln.strip()][0])
    d_exp = sum(c.isdigit() for c in p_text) / len(p_text)
    u_exp = sum(c.isupper() for c in p_text) / len(p_text)
    assert num[0, idx["digit_ratio"]] == pytest.approx(d_exp)
    assert num[0, idx["upper_ratio"]] == pytest.approx(u_exp)
    assert num[0, idx["link_ratio"]] == 0.0
    assert num[1, idx["link_ratio"]] > 0.6
    assert num[2, idx["link_ratio"]] == pytest.approx(len("Third link") / len("**Third link**"))
    # class words preserve duplicates and include id words (card, card, rel, box)
    aside_cls = cls[1, -3]  # path ends with [..., article, aside, ul, li]
    assert aside_cls[0] == aside_cls[1] > 0
    assert aside_cls[2] > 0 and aside_cls[3] > 0


def test_collect_struct_empty_and_comment_rows():
    abc, num, tags, cls = collect_struct(["", "  "], [set(), set()])
    assert abc.shape == (0, 33) and num.shape == (0, STRUCT_NUM_DIM)
    assert tags.shape == (0, STRUCT_PATH) and cls.shape == (0, STRUCT_PATH, STRUCT_CLS_WORDS)

    comment = etree.Comment("x")
    abc, num, tags, cls = collect_struct(["plain", "note"], [set(), {comment}])
    assert np.array_equal(abc, collect_features(["plain", "note"], [set(), {comment}], "ABC"))
    assert np.all(num == 0.0) and np.all(tags == 0) and np.all(cls == 0)
    assert strip_md("## Heading") == "Heading"
    assert strip_md("  - Indented") == "- Indented"
