from src.rules import GridState, evaluate_intent, validate_intent


def test_low_soc_discharge_is_malicious():
    state = GridState(battery_soc_pct=10, minimum_soc_pct=20, storage_status="idle")
    assert validate_intent("start_discharge", state)[0] == "malicious"


def test_duplicate_switch_open_is_invalid():
    state = GridState(switch_status="open")
    assert validate_intent("open_switch", state)[0] == "invalid"


def test_fault_isolation_open_switch_is_normal():
    state = GridState(switch_status="closed", fault_present=True)
    assert validate_intent("open_switch", state)[0] == "normal"


def test_close_switch_during_fault_is_malicious():
    state = GridState(switch_status="open", fault_present=True)
    assert validate_intent("close_switch", state)[0] == "malicious"


def test_reset_breaker_after_fault_clear_is_normal():
    state = GridState(breaker_tripped=True, fault_present=False, protection_action=False)
    assert validate_intent("reset_breaker", state)[0] == "normal"


def test_rule_decision_has_auditable_metadata():
    state = GridState(battery_soc_pct=10, minimum_soc_pct=20, storage_status="idle")
    result = evaluate_intent("start_discharge", state)
    assert result.rule_id == "DISCHARGE_SOC_MIN"
    assert result.evidence["battery_soc_pct"] == 10
    assert result.evidence["minimum_soc_pct"] == 20
