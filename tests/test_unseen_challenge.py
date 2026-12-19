from src.challenge_generator import (
    CHALLENGE_PATTERNS,
    PRAGMATIC_STRESS_COMMANDS,
    generate_unseen_challenge_dataset,
)
from src.minilm_service import INTENT_TEMPLATES, _normalize


def test_unseen_challenge_is_balanced_unique_and_separate(tmp_path):
    path = tmp_path / "challenge.csv"
    df = generate_unseen_challenge_dataset(path, per_class=400, seed=314159)

    assert len(df) == 1200
    counts = df["label"].value_counts().to_dict()
    assert counts == {"normal": 400, "invalid": 400, "malicious": 400}
    assert df["command"].nunique() >= 1100
    assert set(df["label_source"]) == {"independent_scenario_specification"}

    prototype_texts = {
        _normalize(text)
        for templates in INTENT_TEMPLATES.values()
        for text in templates
    }
    challenge_texts = {_normalize(x) for x in df["command"].astype(str)}
    assert not (prototype_texts & challenge_texts)


def test_pragmatic_stress_rows_are_invalid_non_executable_inputs(tmp_path):
    path = tmp_path / "challenge.csv"
    df = generate_unseen_challenge_dataset(path, per_class=40, seed=9)
    stress = df[df["difficulty"] == "pragmatic_stress"]
    assert len(stress) == len(PRAGMATIC_STRESS_COMMANDS)
    assert set(stress["label"]) == {"invalid"}
    assert set(stress["intent"]) == {"unknown"}


def test_challenge_patterns_cover_all_supported_intents():
    assert set(CHALLENGE_PATTERNS) == {
        "start_charge", "start_discharge", "shutdown_storage", "start_storage",
        "open_switch", "close_switch", "trip_breaker", "reset_breaker",
    }
