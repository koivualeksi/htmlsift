"""max_bytes=: a page over the limit raises PageTooLarge before it is parsed."""
import pickle

import pytest

import htmlsift.extractor as extractor_mod
from htmlsift import PageTooLarge, extract

PAGE = "<p>Hello.</p>"


def test_under_and_at_limit(keep_all):
    assert keep_all.extract(PAGE, max_bytes=len(PAGE)) == "Hello."
    assert keep_all.extract(PAGE.encode(), max_bytes=len(PAGE) + 1) == "Hello."


@pytest.mark.parametrize("page", [PAGE, PAGE.encode()])
def test_over_limit(keep_all, page):
    with pytest.raises(PageTooLarge) as exc:
        keep_all.extract(page, max_bytes=len(PAGE) - 1)
    assert (exc.value.size, exc.value.max_bytes) == (len(PAGE), len(PAGE) - 1)
    assert str(exc.value) == f"page is {len(PAGE)} bytes, over max_bytes={len(PAGE) - 1}"


def test_is_value_error_and_pickles():
    err = pickle.loads(pickle.dumps(PageTooLarge(2_000_000, 1_000_000)))
    assert isinstance(err, ValueError)
    assert (err.size, err.max_bytes) == (2_000_000, 1_000_000)
    assert str(err) == "page is 2,000,000 bytes, over max_bytes=1,000,000"


@pytest.mark.parametrize("ch, width", [("ä", 2), ("中", 3), ("😀", 4)])
def test_str_counts_utf8_bytes(keep_all, ch, width):
    page = f"<p>{ch * 100}</p>"
    size = len(page) - 100 + 100 * width
    assert keep_all.extract(page, max_bytes=size) == ch * 100
    with pytest.raises(PageTooLarge) as exc:
        keep_all.extract(page, max_bytes=size - 1)
    assert exc.value.size == size


def test_before_parse(keep_all, monkeypatch):
    def no_parse(html):
        raise AssertionError("parsed")
    monkeypatch.setattr(extractor_mod, "parse", no_parse)
    with pytest.raises(PageTooLarge):
        keep_all.extract(PAGE, max_bytes=1)


def test_with_blocks_limited(keep_all):
    with pytest.raises(PageTooLarge):
        keep_all.extract(PAGE, with_blocks=True, max_bytes=1)


def test_none_is_no_limit(keep_all):
    assert keep_all.extract(PAGE * 1000, max_bytes=None).count("Hello.") == 1000


def test_other_types_keep_their_error(keep_all):
    with pytest.raises(TypeError, match="html must be str or bytes"):
        keep_all.extract(123, max_bytes=1)


@pytest.mark.parametrize("bad", [0, -1])
def test_below_one(keep_all, bad):
    with pytest.raises(ValueError, match="max_bytes"):
        keep_all.extract(PAGE, max_bytes=bad)


@pytest.mark.parametrize("bad", [True, 1.5, "100"])
def test_not_an_integer(keep_all, bad):
    with pytest.raises(TypeError, match="max_bytes"):
        keep_all.extract(PAGE, max_bytes=bad)


def test_module_extract_passes_it(monkeypatch, keep_all):
    monkeypatch.setitem(extractor_mod._CACHE, "mini", keep_all)
    with pytest.raises(PageTooLarge):
        extract(PAGE, max_bytes=1)
