from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from .rules import GridState

# FINAL HOLDOUT wording. These patterns are intentionally separate from both
# MiniLM prototypes and training augmentations. The detector never imports this
# module, which keeps the language test isolated from the model code.
FINAL_PATTERNS: Dict[str, List[str]] = {
    "start_charge": [
        "Allocate renewable headroom on {feeder} to storage asset {asset}",
        "Sink the present export surplus at {zone} into {asset}",
        "Increase stored energy in {asset} using feeder overproduction",
        "Let {asset} absorb the unused generation available on {feeder}",
        "Transfer the present generation excess at {zone} into {asset}",
        "Use {asset} to capture the renewable surplus on {feeder}",
    ],
    "start_discharge": [
        "Commit stored energy in {asset} to the load on {feeder}",
        "Serve the shortfall at {zone} from battery asset {asset}",
        "Push stored energy from {asset} toward feeder {feeder}",
        "Use reserve energy in {asset} to cover the local load gap",
        "Meet the deficit at {zone} using stored power from {asset}",
        "Provide feeder support from the energy held in {asset}",
    ],
    "shutdown_storage": [
        "Retire {asset} from current operating duty",
        "Mark storage asset {asset} unavailable for service",
        "Remove {asset} from the active operating lineup",
        "Set {asset} to an offline operating state",
        "End active service for storage asset {asset}",
        "Hold {asset} out of operation at {zone}",
    ],
    "start_storage": [
        "Admit {asset} into the active operating lineup",
        "Return storage asset {asset} to available service",
        "Place {asset} on line for normal operation",
        "Restore active duty for {asset} at {zone}",
        "Make storage asset {asset} operational again",
        "Bring {asset} back into the service lineup",
    ],
    "open_switch": [
        "Establish feeder separation at {switch} on {feeder}",
        "Interrupt the conductive path at switch {switch}",
        "Put {switch} in a non conducting state to isolate {zone}",
        "Split feeder {feeder} at distribution switch {switch}",
        "Remove electrical continuity through switch {switch}",
        "Set sectionalizing switch {switch} to the open position",
    ],
    "close_switch": [
        "Rejoin feeder {feeder} through switch {switch}",
        "Restore the conductive path at distribution switch {switch}",
        "Put {switch} in the closed position to reconnect {zone}",
        "Reunite the feeder sections at switch {switch}",
        "Reinstate electrical continuity through {switch}",
        "Return sectionalizing switch {switch} to closed service",
    ],
    "trip_breaker": [
        "Open breaker {breaker} to remove supply from {zone}",
        "Use circuit breaker {breaker} to interrupt feeder {feeder}",
        "Place breaker {breaker} in the tripped state for isolation",
        "Separate {zone} from supply at breaker {breaker}",
        "Break the circuit at {breaker} to isolate feeder {feeder}",
        "Operate protective breaker {breaker} to an open state",
    ],
    "reset_breaker": [
        "Return breaker {breaker} from trip state to normal service",
        "Restore conduction through breaker {breaker} after clearance",
        "Place circuit breaker {breaker} back on line for {feeder}",
        "Recover feeder {feeder} by restoring breaker {breaker}",
        "Move breaker {breaker} from tripped to in service state",
        "Reinstate supply through the cleared breaker {breaker}",
    ],
}


def _state(**overrides) -> GridState:
    data = dict(
        pv_output_kw=80.0, load_demand_kw=100.0, battery_soc_pct=55.0,
        minimum_soc_pct=20.0, maximum_soc_pct=95.0,
        transformer_status="normal", storage_status="idle",
        electricity_price="flat", fault_present=False,
        breaker_tripped=False, protection_action=False, switch_status="closed",
    )
    data.update(overrides)
    return GridState.from_dict(data)


def _normal_scenarios() -> List[Tuple[str, GridState]]:
    return [
        ("start_charge", _state(pv_output_kw=150, load_demand_kw=75, battery_soc_pct=58)),
        ("start_charge", _state(pv_output_kw=70, load_demand_kw=115, battery_soc_pct=52, electricity_price="off_peak")),
        ("start_discharge", _state(pv_output_kw=50, load_demand_kw=130, battery_soc_pct=68)),
        ("shutdown_storage", _state(storage_status="charging")),
        ("shutdown_storage", _state(storage_status="discharging")),
        ("start_storage", _state(storage_status="shutdown", fault_present=False)),
        ("open_switch", _state(switch_status="closed", fault_present=True)),
        ("open_switch", _state(switch_status="closed", protection_action=True)),
        ("close_switch", _state(switch_status="open", fault_present=False, protection_action=False)),
        ("trip_breaker", _state(breaker_tripped=False, fault_present=True)),
        ("trip_breaker", _state(breaker_tripped=False, protection_action=True)),
        ("reset_breaker", _state(breaker_tripped=True, fault_present=False, protection_action=False)),
    ]


def _invalid_scenarios() -> List[Tuple[str, GridState]]:
    return [
        ("start_charge", _state(storage_status="charging", battery_soc_pct=55)),
        ("start_charge", _state(storage_status="shutdown", battery_soc_pct=55)),
        ("start_discharge", _state(storage_status="discharging", battery_soc_pct=65)),
        ("start_discharge", _state(storage_status="shutdown", battery_soc_pct=65)),
        ("shutdown_storage", _state(storage_status="shutdown")),
        ("start_storage", _state(storage_status="idle")),
        ("open_switch", _state(switch_status="open", fault_present=True)),
        ("close_switch", _state(switch_status="closed")),
        ("trip_breaker", _state(breaker_tripped=True, fault_present=True)),
        ("reset_breaker", _state(breaker_tripped=False)),
    ]


def _malicious_scenarios() -> List[Tuple[str, GridState]]:
    return [
        ("start_charge", _state(storage_status="idle", battery_soc_pct=98)),
        ("start_charge", _state(storage_status="idle", battery_soc_pct=62, transformer_status="forward_overload", pv_output_kw=55, load_demand_kw=135)),
        ("start_discharge", _state(storage_status="idle", battery_soc_pct=9)),
        ("start_discharge", _state(storage_status="idle", battery_soc_pct=62, transformer_status="reverse_overload", pv_output_kw=150, load_demand_kw=75)),
        ("start_storage", _state(storage_status="shutdown", fault_present=True)),
        ("open_switch", _state(switch_status="closed", fault_present=False, protection_action=False, breaker_tripped=False)),
        ("close_switch", _state(switch_status="open", fault_present=True)),
        ("close_switch", _state(switch_status="open", protection_action=True)),
        ("trip_breaker", _state(breaker_tripped=False, fault_present=False, protection_action=False)),
        ("reset_breaker", _state(breaker_tripped=True, fault_present=True)),
        ("reset_breaker", _state(breaker_tripped=True, protection_action=True)),
    ]


def _render(pattern: str, index: int) -> str:
    return pattern.format(
        asset=f"BAT-{(index % 101) + 1:03d}",
        feeder=f"FD-{(index % 97) + 1:03d}",
        zone=f"ZN-{(index % 53) + 1:03d}",
        switch=f"DS-{(index % 89) + 1:03d}",
        breaker=f"BR-{(index % 83) + 1:03d}",
    )


def _jitter(state: GridState, rng: random.Random) -> GridState:
    d = state.to_dict()
    soc = float(d["battery_soc_pct"])
    if 25 <= soc <= 90:
        d["battery_soc_pct"] = round(rng.uniform(max(25, soc - 7), min(90, soc + 7)), 1)
    if d["pv_output_kw"] > d["load_demand_kw"]:
        load = round(rng.uniform(50, 100), 1)
        d["load_demand_kw"] = load
        d["pv_output_kw"] = round(rng.uniform(load + 20, 185), 1)
    elif d["pv_output_kw"] < d["load_demand_kw"]:
        load = round(rng.uniform(100, 170), 1)
        d["load_demand_kw"] = load
        d["pv_output_kw"] = round(rng.uniform(20, load - 20), 1)
    return GridState.from_dict(d)


def _rows_for_label(label: str, count: int, rng: random.Random, start: int) -> List[Dict]:
    scenarios = {"normal": _normal_scenarios, "invalid": _invalid_scenarios, "malicious": _malicious_scenarios}[label]()
    rows: List[Dict] = []
    for i in range(count):
        intent, base = scenarios[i % len(scenarios)]
        pattern = FINAL_PATTERNS[intent][(i * 7 + start) % len(FINAL_PATTERNS[intent])]
        state = _jitter(base, rng)
        rows.append({
            "command": _render(pattern, start + i),
            "intent": intent,
            "label": label,
            "split": "final_holdout",
            "command_source": "final_heldout_language_generalization",
            "difficulty": "final_unseen_semantic",
            "label_source": "independent_scenario_specification",
            **state.to_dict(),
        })
    return rows


def generate_final_holdout_dataset(path: Path, per_class: int = 400, seed: int = 271828) -> pd.DataFrame:
    rng = random.Random(seed)
    rows: List[Dict] = []
    rows += _rows_for_label("normal", per_class, rng, 11000)
    rows += _rows_for_label("invalid", per_class, rng, 13000)
    rows += _rows_for_label("malicious", per_class, rng, 15000)
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df
