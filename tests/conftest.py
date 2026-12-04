import copy

import pytest

from balaji_forecast.config import Settings, load_settings
from balaji_forecast.data.generate import generate


def make_settings(root, **generator_overrides) -> Settings:
    base = load_settings()
    raw = copy.deepcopy(base.raw)
    raw["generator"].update(generator_overrides)
    return Settings(raw=raw, root=root)


@pytest.fixture(scope="session")
def clean_data(tmp_path_factory):
    """Full history, no injected errors: used to test the demand mechanics."""
    settings = make_settings(tmp_path_factory.mktemp("clean"), inject_errors=False)
    return generate(settings)


@pytest.fixture
def small_settings(tmp_path):
    """Settings writing into a temp folder; used with a short history for speed."""
    return make_settings(tmp_path)
