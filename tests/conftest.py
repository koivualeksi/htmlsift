from types import SimpleNamespace

import numpy as np
import pytest

from htmlsift import Extractor


@pytest.fixture
def keep_all():
    """An Extractor whose dummy model scores every line 1.0."""
    ex = Extractor()
    ex._model = SimpleNamespace(
        struct_features=lambda lines, src: None,
        strip_md=False,
        tok=None,
        cap=0,
        infer_fn=lambda page: np.ones(len(page["blocks"]), dtype=np.float32),
    )
    return ex
