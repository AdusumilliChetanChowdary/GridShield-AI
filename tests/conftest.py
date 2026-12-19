import pytest


@pytest.fixture(autouse=True)
def offline_unit_tests(monkeypatch):
    # Model inference is measured by evaluate_model.py, not mocked into a score.
    monkeypatch.setenv("GRIDSHIELD_BACKEND", "lexical")
