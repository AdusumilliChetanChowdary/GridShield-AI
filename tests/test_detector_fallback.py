from src.minilm_service import MiniLMService


def test_lexical_fallback_detects_discharge():
    intent, score = MiniLMService._lexical_fallback("Please discharge the battery now")
    assert intent == "start_discharge"
    assert score > 0.3


def test_lexical_fallback_detects_close_switch():
    intent, score = MiniLMService._lexical_fallback("Close the feeder switch")
    assert intent == "close_switch"
    assert score > 0.3


def test_lexical_fallback_rejects_unrelated_text():
    intent, score = MiniLMService._lexical_fallback("Prepare tomorrow's weather report")
    assert intent == "unknown"
    assert score < 0.3
