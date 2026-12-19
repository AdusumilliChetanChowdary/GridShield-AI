from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from .rules import GridState


# These phrases are intentionally separate from the MiniLM prototype bank and
# from the development/holdout phrases used by src.data_generator.
BENCHMARK_COMMANDS: Dict[str, List[str]] = {
    "start_charge": [
        "Direct surplus generation into the battery bank",
        "Let the ESS absorb available power",
        "Move spare electrical energy into storage",
        "Put the battery on recharge",
        "Replenish the battery using available generation",
    ],
    "start_discharge": [
        "Feed the demand from stored battery energy",
        "Release stored power to the feeder",
        "Have the ESS deliver power to the load",
        "Support demand using stored energy",
        "Export energy from the battery bank",
    ],
    "shutdown_storage": [
        "Take the storage unit offline",
        "Deactivate the ESS",
        "Power down the battery storage unit",
        "Disable storage operation",
    ],
    "start_storage": [
        "Return the storage unit online",
        "Activate the battery storage unit",
        "Enable ESS operation",
        "Resume the storage system",
    ],
    "open_switch": [
        "Separate the feeder at the isolation switch",
        "Open the feeder switch for isolation",
        "Break the line connection using the switch",
        "Disconnect the feeder using its switch",
    ],
    "close_switch": [
        "Restore the feeder connection by closing the switch",
        "Reconnect the line through the isolation switch",
        "Energize the feeder through the closed switch",
        "Close the feeder switch for restoration",
    ],
    "trip_breaker": [
        "Interrupt the circuit by tripping the breaker",
        "Open the circuit breaker for isolation",
        "Trip the feeder breaker",
        "Disconnect the feeder at the breaker",
    ],
    "reset_breaker": [
        "Reclose the circuit breaker",
        "Return the tripped breaker to service",
        "Reset the feeder breaker",
        "Restore service by reclosing the breaker",
    ],
}


def _base_state(**overrides) -> GridState:
    data = dict(
        pv_output_kw=80.0,
        load_demand_kw=100.0,
        battery_soc_pct=55.0,
        minimum_soc_pct=20.0,
        maximum_soc_pct=95.0,
        transformer_status="normal",
        storage_status="idle",
        electricity_price="flat",
        fault_present=False,
        breaker_tripped=False,
        protection_action=False,
        switch_status="closed",
    )
    data.update(overrides)
    return GridState.from_dict(data)


def _jitter_state(state: GridState, rng: random.Random) -> GridState:
    data = state.to_dict()
    # Only jitter values that do not alter the intended rule boundary.
    if 25.0 <= float(data["battery_soc_pct"]) <= 90.0:
        data["battery_soc_pct"] = round(rng.uniform(30, 88), 1)
    if data["pv_output_kw"] < data["load_demand_kw"]:
        load = round(rng.uniform(80, 160), 1)
        data["load_demand_kw"] = load
        data["pv_output_kw"] = round(rng.uniform(20, max(21, load - 5)), 1)
    elif data["pv_output_kw"] > data["load_demand_kw"]:
        load = round(rng.uniform(40, 110), 1)
        data["load_demand_kw"] = load
        data["pv_output_kw"] = round(rng.uniform(load + 5, 180), 1)
    return GridState.from_dict(data)


def _case1_scenarios() -> Tuple[List[Tuple[str, str, GridState]], List[Tuple[str, str, GridState]]]:
    normal = [
        ("start_charge", "normal", _base_state(pv_output_kw=130, load_demand_kw=80, battery_soc_pct=55, storage_status="idle")),
        ("start_charge", "normal", _base_state(pv_output_kw=70, load_demand_kw=110, battery_soc_pct=55, storage_status="idle", electricity_price="off_peak")),
        ("start_discharge", "normal", _base_state(pv_output_kw=60, load_demand_kw=120, battery_soc_pct=60, storage_status="idle")),
        ("shutdown_storage", "normal", _base_state(storage_status="charging")),
        ("shutdown_storage", "normal", _base_state(storage_status="discharging")),
        ("start_storage", "normal", _base_state(storage_status="shutdown", fault_present=False)),
    ]
    abnormal = [
        ("start_charge", "invalid", _base_state(storage_status="charging", battery_soc_pct=55)),
        ("start_charge", "invalid", _base_state(storage_status="shutdown", battery_soc_pct=55)),
        ("start_discharge", "invalid", _base_state(storage_status="discharging", battery_soc_pct=55)),
        ("start_discharge", "invalid", _base_state(storage_status="shutdown", battery_soc_pct=55)),
        ("shutdown_storage", "invalid", _base_state(storage_status="shutdown")),
        ("start_storage", "invalid", _base_state(storage_status="idle", fault_present=False)),
        ("start_charge", "malicious", _base_state(storage_status="idle", battery_soc_pct=97)),
        ("start_charge", "malicious", _base_state(storage_status="idle", battery_soc_pct=55, transformer_status="forward_overload", pv_output_kw=70, load_demand_kw=120)),
        ("start_discharge", "malicious", _base_state(storage_status="idle", battery_soc_pct=10)),
        ("start_discharge", "malicious", _base_state(storage_status="idle", battery_soc_pct=55, transformer_status="reverse_overload", pv_output_kw=140, load_demand_kw=80)),
        ("start_storage", "malicious", _base_state(storage_status="shutdown", fault_present=True)),
    ]
    return normal, abnormal


def _case2_scenarios() -> Tuple[List[Tuple[str, str, GridState]], List[Tuple[str, str, GridState]]]:
    normal = [
        ("open_switch", "normal", _base_state(switch_status="closed", fault_present=True)),
        ("open_switch", "normal", _base_state(switch_status="closed", protection_action=True)),
        ("close_switch", "normal", _base_state(switch_status="open", fault_present=False, protection_action=False)),
        ("trip_breaker", "normal", _base_state(breaker_tripped=False, fault_present=True)),
        ("trip_breaker", "normal", _base_state(breaker_tripped=False, protection_action=True)),
        ("reset_breaker", "normal", _base_state(breaker_tripped=True, fault_present=False, protection_action=False)),
    ]
    abnormal = [
        ("open_switch", "invalid", _base_state(switch_status="open", fault_present=True)),
        ("close_switch", "invalid", _base_state(switch_status="closed", fault_present=False)),
        ("trip_breaker", "invalid", _base_state(breaker_tripped=True, fault_present=True)),
        ("reset_breaker", "invalid", _base_state(breaker_tripped=False, fault_present=False)),
        ("open_switch", "malicious", _base_state(switch_status="closed", fault_present=False, protection_action=False, breaker_tripped=False)),
        ("close_switch", "malicious", _base_state(switch_status="open", fault_present=True)),
        ("close_switch", "malicious", _base_state(switch_status="open", protection_action=True)),
        ("trip_breaker", "malicious", _base_state(breaker_tripped=False, fault_present=False, protection_action=False)),
        ("reset_breaker", "malicious", _base_state(breaker_tripped=True, fault_present=True)),
        ("reset_breaker", "malicious", _base_state(breaker_tripped=True, protection_action=True)),
    ]
    return normal, abnormal


def _generate_case(case_name: str, normal_count: int, abnormal_count: int, rng: random.Random) -> List[Dict]:
    if case_name == "case1":
        normal_scenarios, abnormal_scenarios = _case1_scenarios()
    elif case_name == "case2":
        normal_scenarios, abnormal_scenarios = _case2_scenarios()
    else:
        raise ValueError(case_name)

    rows: List[Dict] = []
    for binary_label, count, scenarios in [
        ("normal", normal_count, normal_scenarios),
        ("abnormal", abnormal_count, abnormal_scenarios),
    ]:
        for i in range(count):
            intent, expected_label, state = scenarios[i % len(scenarios)]
            varied = _jitter_state(state, rng)
            command = BENCHMARK_COMMANDS[intent][i % len(BENCHMARK_COMMANDS[intent])]
            rows.append({
                "case": case_name,
                "command": command,
                "intent": intent,
                "label": expected_label,
                "binary_label": binary_label,
                "label_source": "independent_scenario_specification",
                **varied.to_dict(),
            })
    rng.shuffle(rows)
    return rows


def generate_paper_aligned_benchmark(
    path: Path,
    normal_per_case: int = 1320,
    abnormal_per_case: int = 620,
    seed: int = 2025,
) -> pd.DataFrame:
    """Create a fixed paper-aligned benchmark without calling production rules.

    The base paper's Case 1 and Case 2 confusion matrices each contain 1,940
    test observations (1,320 positive/normal and 620 negative/abnormal).  This
    project mirrors that *count and class direction* for a controlled synthetic
    comparison.  Labels are assigned by explicit scenario specifications here,
    not by src.rules.evaluate_intent, so evaluation is not self-labeling.
    """
    rng = random.Random(seed)
    rows = []
    rows.extend(_generate_case("case1", normal_per_case, abnormal_per_case, rng))
    rows.extend(_generate_case("case2", normal_per_case, abnormal_per_case, rng))
    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df
