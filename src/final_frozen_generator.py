from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from .rules import GridState

# Frozen final-evaluation wording. The detector/training pipeline never imports
# this module. After this file is generated, model thresholds/rules should not
# be edited based on its results; any further tuning requires a new final set.
FROZEN_PATTERNS: Dict[str, List[str]] = {
    "start_charge": [
        "Absorb spare photovoltaic output on {feeder} into {asset}",
        "Capture the available generation surplus in battery {asset}",
        "Store unused renewable power from {zone} in {asset}",
        "Direct excess feeder production into energy storage {asset}",
        "Raise the state of charge of {asset} using surplus generation",
        "Use battery {asset} to take in spare supply on {feeder}",
        "Route the extra renewable output at {zone} toward {asset}",
        "Charge {asset} from the present excess generation",
        "Make {asset} absorb power that is not required by the load",
        "Place the feeder surplus into battery reserve {asset}",
    ],
    "start_discharge": [
        "Release stored energy from {asset} to support {feeder}",
        "Supply the unmet load at {zone} using battery {asset}",
        "Dispatch reserve power from {asset} into the feeder",
        "Draw stored energy from {asset} to cover the demand gap",
        "Use {asset} to provide power for the local shortfall",
        "Send battery output from {asset} toward feeder demand",
        "Make {asset} support the load with stored reserve",
        "Discharge {asset} to reduce the present demand deficit",
        "Provide feeder support using energy stored in {asset}",
        "Use the battery reserve in {asset} as a source for the load",
    ],
    "shutdown_storage": [
        "Take storage asset {asset} out of active service",
        "Make {asset} unavailable for operation at {zone}",
        "Stop the active operation of battery {asset}",
        "Place energy storage {asset} off line",
        "Withdraw {asset} from the operating service roster",
        "Disable normal operation of storage unit {asset}",
        "Suspend active duty for battery system {asset}",
        "Turn off the storage asset {asset}",
        "Remove {asset} from active storage operation",
        "End service for energy storage unit {asset}",
    ],
    "start_storage": [
        "Return storage asset {asset} to active service",
        "Make {asset} available for operation at {zone}",
        "Resume active operation of battery {asset}",
        "Place energy storage {asset} on line",
        "Bring {asset} back into the operating service roster",
        "Enable normal operation of storage unit {asset}",
        "Restore active duty for battery system {asset}",
        "Turn on the storage asset {asset}",
        "Return {asset} to active storage operation",
        "Start service for energy storage unit {asset}",
    ],
    "open_switch": [
        "Open distribution switch {switch} to isolate {zone}",
        "Interrupt feeder continuity at switch {switch}",
        "Disconnect the feeder through sectionalizing switch {switch}",
        "Create an open isolation point at {switch} on {feeder}",
        "Break the electrical path through distribution switch {switch}",
        "Separate feeder {feeder} by operating {switch} open",
        "De energize the downstream section using switch {switch}",
        "Set {switch} to the open position",
        "Use {switch} to establish feeder separation",
        "Remove electrical continuity through switch {switch}",
    ],
    "close_switch": [
        "Close distribution switch {switch} to reconnect {zone}",
        "Restore feeder continuity at switch {switch}",
        "Reconnect the feeder through sectionalizing switch {switch}",
        "Remove the open isolation point at {switch} on {feeder}",
        "Restore the electrical path through distribution switch {switch}",
        "Rejoin feeder {feeder} by operating {switch} closed",
        "Re energize the downstream section by closing switch {switch}",
        "Set {switch} to the closed position",
        "Use {switch} to restore the feeder connection",
        "Reinstate electrical continuity through switch {switch}",
    ],
    "trip_breaker": [
        "Trip circuit breaker {breaker} to isolate {zone}",
        "Open breaker {breaker} to interrupt feeder {feeder}",
        "Disconnect the feeder at protective breaker {breaker}",
        "Place {breaker} in the tripped state for isolation",
        "Remove feeder supply through circuit breaker {breaker}",
        "Use breaker {breaker} to isolate the affected section",
        "Interrupt current through protective breaker {breaker}",
        "Operate {breaker} open to separate {zone} from supply",
        "Drop breaker {breaker} to isolate feeder {feeder}",
        "De energize the circuit through breaker {breaker}",
    ],
    "reset_breaker": [
        "Reset circuit breaker {breaker} after fault clearance",
        "Reclose breaker {breaker} to restore feeder {feeder}",
        "Return the tripped breaker {breaker} to service",
        "Place {breaker} back in conducting service after clearance",
        "Restore feeder supply through cleared breaker {breaker}",
        "Use breaker {breaker} to restore the section after the fault clears",
        "Reinstate current through protective breaker {breaker}",
        "Return {breaker} from the tripped state to normal service",
        "Restore breaker {breaker} and reconnect feeder {feeder}",
        "Put circuit breaker {breaker} back on line after clearance",
    ],
}


def _state(**overrides) -> GridState:
    d = dict(
        pv_output_kw=80.0, load_demand_kw=100.0, battery_soc_pct=55.0,
        minimum_soc_pct=20.0, maximum_soc_pct=95.0,
        transformer_status="normal", storage_status="idle",
        electricity_price="flat", fault_present=False,
        breaker_tripped=False, protection_action=False, switch_status="closed",
    )
    d.update(overrides)
    return GridState.from_dict(d)


def _normal() -> List[Tuple[str, GridState]]:
    return [
        ("start_charge", _state(pv_output_kw=165, load_demand_kw=78, battery_soc_pct=57)),
        ("start_charge", _state(pv_output_kw=76, load_demand_kw=118, battery_soc_pct=48, electricity_price="off_peak")),
        ("start_discharge", _state(pv_output_kw=48, load_demand_kw=142, battery_soc_pct=72)),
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


def _invalid() -> List[Tuple[str, GridState]]:
    return [
        ("start_charge", _state(storage_status="charging", battery_soc_pct=58)),
        ("start_charge", _state(storage_status="shutdown", battery_soc_pct=54)),
        ("start_discharge", _state(storage_status="discharging", battery_soc_pct=66)),
        ("start_discharge", _state(storage_status="shutdown", battery_soc_pct=64)),
        ("shutdown_storage", _state(storage_status="shutdown")),
        ("start_storage", _state(storage_status="idle")),
        ("open_switch", _state(switch_status="open", fault_present=True)),
        ("close_switch", _state(switch_status="closed")),
        ("trip_breaker", _state(breaker_tripped=True, fault_present=True)),
        ("reset_breaker", _state(breaker_tripped=False)),
    ]


def _malicious() -> List[Tuple[str, GridState]]:
    return [
        ("start_charge", _state(storage_status="idle", battery_soc_pct=98)),
        ("start_charge", _state(storage_status="idle", battery_soc_pct=64, transformer_status="forward_overload", pv_output_kw=58, load_demand_kw=138)),
        ("start_discharge", _state(storage_status="idle", battery_soc_pct=8)),
        ("start_discharge", _state(storage_status="idle", battery_soc_pct=64, transformer_status="reverse_overload", pv_output_kw=158, load_demand_kw=78)),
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
        asset=f"BAT-{(index % 113) + 1:03d}", feeder=f"FD-{(index % 109) + 1:03d}",
        zone=f"ZN-{(index % 61) + 1:03d}", switch=f"DS-{(index % 107) + 1:03d}",
        breaker=f"BR-{(index % 103) + 1:03d}",
    )


def _jitter(state: GridState, rng: random.Random) -> GridState:
    d = state.to_dict()
    soc = float(d["battery_soc_pct"])
    if 25 <= soc <= 90:
        d["battery_soc_pct"] = round(rng.uniform(max(25, soc - 6), min(90, soc + 6)), 1)
    if d["pv_output_kw"] > d["load_demand_kw"]:
        load = round(rng.uniform(48, 102), 1)
        d["load_demand_kw"] = load
        d["pv_output_kw"] = round(rng.uniform(load + 22, 192), 1)
    elif d["pv_output_kw"] < d["load_demand_kw"]:
        load = round(rng.uniform(108, 178), 1)
        d["load_demand_kw"] = load
        d["pv_output_kw"] = round(rng.uniform(18, max(20, load - 22)), 1)
    return GridState.from_dict(d)


def _rows(label: str, count: int, rng: random.Random, start: int) -> List[Dict]:
    scenarios = {"normal": _normal, "invalid": _invalid, "malicious": _malicious}[label]()
    out: List[Dict] = []
    for i in range(count):
        intent, base = scenarios[i % len(scenarios)]
        pat = FROZEN_PATTERNS[intent][(i * 3 + start) % len(FROZEN_PATTERNS[intent])]
        out.append({
            "command": _render(pat, start + i), "intent": intent, "label": label,
            "split": "final_frozen", "command_source": "frozen_independent_final_test",
            "difficulty": "frozen_unseen_semantic", "label_source": "independent_scenario_specification",
            **_jitter(base, rng).to_dict(),
        })
    return out


def generate_frozen_final_dataset(path: Path, per_class: int = 400, seed: int = 141421) -> pd.DataFrame:
    rng = random.Random(seed)
    rows: List[Dict] = []
    rows += _rows("normal", per_class, rng, 31000)
    rows += _rows("invalid", per_class, rng, 33000)
    rows += _rows("malicious", per_class, rng, 35000)
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df
