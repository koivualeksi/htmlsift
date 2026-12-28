"""htmlsift -- web main-content extraction (HTML in, clean text/HTML/markdown out).

    from htmlsift import Extractor, PageTooLarge, extract
"""
from .extractor import Extractor, PageTooLarge, extract

__version__ = "0.6.0"

__all__ = ["Extractor", "PageTooLarge", "extract"]
