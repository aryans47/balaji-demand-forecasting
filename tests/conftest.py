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


@pytest.fixture(scope="session")
def cleaned(clean_data):
    """Distributor-level cleaned demand from the clean dataset."""
    from balaji_forecast.features.clean_demand import clean_distributor_demand
    t = clean_data.tables
    return clean_distributor_demand(t["secondary_sales"], t["distributors"])


@pytest.fixture(scope="session")
def panel(clean_data, cleaned):
    from balaji_forecast.features.build_features import extend_panel
    from balaji_forecast.features.clean_demand import promotion_weeks, territory_panel
    promos = clean_data.tables["promotions"]
    return extend_panel(territory_panel(cleaned, promos), promotion_weeks(promos), 4)


@pytest.fixture(scope="session")
def frames(clean_data, panel):
    from balaji_forecast.features.build_features import build_all
    t = clean_data.tables
    return build_all(panel, t["products"], t["territories"], [1, 2, 3, 4])


@pytest.fixture
def small_settings(tmp_path):
    """Settings writing into a temp folder; used with a short history for speed."""
    return make_settings(tmp_path)
