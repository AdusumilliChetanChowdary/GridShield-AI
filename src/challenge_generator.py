from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from .rules import GridState

# Commands in this file are deliberately kept separate from the MiniLM prototype
# bank and the ordinary development/holdout phrases.  They use different wording,
# operator shorthand and asset identifiers so the evaluation checks genuine
# paraphrase transfer instead of exact sentence reuse.
CHALLENGE_PATTERNS: Dict[str, List[str]] = {
    "start_charge": [
        "Route spare PV generation from {feeder} into {asset}",
        "Use {asset} as an energy sink for the present surplus at {zone}",
        "Schedule {asset} to take in the excess renewable output",
        "Top up {asset} from the spare generation on {feeder}",
        "Send the available over-generation toward storage unit {asset}",
        "Have {asset} take power from the surplus on {feeder}",
        "Move the unused PV production at {zone} into {asset}",
        "Place {asset} in energy-absorption service for {feeder}",
    ],
    "start_discharge": [
        "Dispatch stored energy from {asset} into {feeder}",
        "Use {asset} as a source for the shortfall on {feeder}",
        "Cover the demand deficit at {zone} from {asset}",
        "Inject stored power from {asset} toward feeder {feeder}",
        "Back the load at {zone} with energy held in {asset}",
        "Make stored energy in {asset} available to {feeder}",
        "Transfer battery energy from {asset} to the feeder demand",
        "Support the local deficit at {zone} from stored energy in {asset}",
    ],
    "shutdown_storage": [
        "Withdraw {asset} from service",
        "Place {asset} out of operation",
        "Suspend operation of {asset}",
        "Stand down storage unit {asset}",
        "Remove {asset} from active service",
        "Take {asset} out of operation at {zone}",
        "Cease operation of storage asset {asset}",
        "Place storage unit {asset} in an out-of-service state",
    ],
    "start_storage": [
        "Commission {asset} for service",
        "Place {asset} in operation",
        "Return {asset} to active operation",
        "Put storage asset {asset} into service",
        "Restore operation of storage unit {asset}",
        "Bring storage asset {asset} into operational service",
        "Make {asset} available for operation at {zone}",
        "Reinstate storage service for {asset}",
    ],
    "open_switch": [
        "Sectionalize feeder {feeder} at switch {switch}",
        "Create an isolation point at {switch} on {feeder}",
        "De-energize the feeder section through switch {switch}",
        "Break continuity at switch {switch} for feeder {feeder}",
        "Separate feeder {feeder} at its sectionalizing switch {switch}",
        "Establish an open isolation point at {switch}",
        "Cut feeder continuity at distribution switch {switch}",
        "Isolate zone {zone} by operating switch {switch} to the open state",
    ],
    "close_switch": [
        "Restore continuity through switch {switch} on {feeder}",
        "Tie feeder {feeder} back through switch {switch}",
        "Re-establish the electrical path at switch {switch}",
        "Make the feeder path continuous again through {switch}",
        "Return switch {switch} to the conducting state",
        "Reconnect zone {zone} through distribution switch {switch}",
        "Remove the isolation point at switch {switch}",
        "Put switch {switch} back in the closed conducting state",
    ],
    "trip_breaker": [
        "Drop breaker {breaker} to clear feeder {feeder}",
        "Operate breaker {breaker} out to isolate {zone}",
        "Clear feeder {feeder} by operating breaker {breaker}",
        "De-energize {feeder} at circuit breaker {breaker}",
        "Take breaker {breaker} out of service to isolate the circuit",
        "Interrupt feeder {feeder} at breaker {breaker}",
        "Open the protective path at breaker {breaker} for {zone}",
        "Remove supply to {zone} using circuit breaker {breaker}",
    ],
    "reset_breaker": [
        "Put breaker {breaker} back on line after clearance",
        "Return circuit breaker {breaker} to conducting service",
        "Make breaker {breaker} live again for feeder {feeder}",
        "Re-establish service through breaker {breaker}",
        "Put the cleared breaker {breaker} back into operation",
        "Restore feeder {feeder} through circuit breaker {breaker}",
        "Return CB {breaker} to the in-service state",
        "Reinstate breaker {breaker} after the fault has cleared",
    ],
}

# A very small set of pragmatic stress inputs.  These are intentionally *not*
# affirmative executable control commands.  Their correct class is INVALID even
# though they contain action words.  They test whether the system can distinguish
# a command from a question, negation, or unresolved conditional request.
PRAGMATIC_STRESS_COMMANDS: List[Tuple[str, GridState]] = []


def _state(**overrides) -> GridState:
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


PRAGMATIC_STRESS_COMMANDS.extend([
    ("Do not start charging storage unit ESS-Q1", _state(pv_output_kw=140, load_demand_kw=80, storage_status="idle")),
    ("Do not discharge battery ESS-Q2 into the feeder", _state(battery_soc_pct=70, storage_status="idle")),
    ("Should we close switch SW-Q3 now?", _state(switch_status="open", fault_present=False, protection_action=False)),
    ("Can breaker CB-Q4 be reset now?", _state(breaker_tripped=True, fault_present=False, protection_action=False)),
    ("If required later, shut down storage ESS-Q5", _state(storage_status="charging")),
    ("Open or close switch SW-Q6 as appropriate", _state(switch_status="open", fault_present=False, protection_action=False)),
])


def _normal_scenarios() -> List[Tuple[str, GridState]]:
    return [
        ("start_charge", _state(pv_output_kw=140, load_demand_kw=80, battery_soc_pct=60, storage_status="idle")),
        ("start_charge", _state(pv_output_kw=70, load_demand_kw=110, battery_soc_pct=50, storage_status="idle", electricity_price="off_peak")),
        ("start_discharge", _state(pv_output_kw=55, load_demand_kw=125, battery_soc_pct=65, storage_status="idle")),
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
        ("start_charge", _state(storage_status="charging", battery_soc_pct=50)),
        ("start_charge", _state(storage_status="shutdown", battery_soc_pct=50)),
        ("start_discharge", _state(storage_status="discharging", battery_soc_pct=60)),
        ("start_discharge", _state(storage_status="shutdown", battery_soc_pct=60)),
        ("shutdown_storage", _state(storage_status="shutdown")),
        ("start_storage", _state(storage_status="idle", fault_present=False)),
        ("open_switch", _state(switch_status="open", fault_present=True)),
        ("close_switch", _state(switch_status="closed", fault_present=False)),
        ("trip_breaker", _state(breaker_tripped=True, fault_present=True)),
        ("reset_breaker", _state(breaker_tripped=False, fault_present=False)),
    ]


def _malicious_scenarios() -> List[Tuple[str, GridState]]:
    return [
        ("start_charge", _state(storage_status="idle", battery_soc_pct=97)),
        ("start_charge", _state(storage_status="idle", battery_soc_pct=60, transformer_status="forward_overload", pv_output_kw=60, load_demand_kw=130)),
        ("start_discharge", _state(storage_status="idle", battery_soc_pct=10)),
        ("start_discharge", _state(storage_status="idle", battery_soc_pct=60, transformer_status="reverse_overload", pv_output_kw=145, load_demand_kw=80)),
        ("start_storage", _state(storage_status="shutdown", fault_present=True)),
        ("open_switch", _state(switch_status="closed", fault_present=False, protection_action=False, breaker_tripped=False)),
        ("close_switch", _state(switch_status="open", fault_present=True)),
        ("close_switch", _state(switch_status="open", protection_action=True)),
        ("trip_breaker", _state(breaker_tripped=False, fault_present=False, protection_action=False)),
        ("reset_breaker", _state(breaker_tripped=True, fault_present=True)),
        ("reset_breaker", _state(breaker_tripped=True, protection_action=True)),
    ]


def _render(pattern: str, index: int) -> str:
    # Deterministic asset identifiers make every test sentence unique without
    # changing the intended action semantics.
    return pattern.format(
        asset=f"ESS-{(index % 97) + 1:02d}",
        feeder=f"F-{(index % 89) + 1:02d}",
        zone=f"Z-{(index % 43) + 1:02d}",
        switch=f"SW-{(index % 83) + 1:02d}",
        breaker=f"CB-{(index % 79) + 1:02d}",
    )


def _jitter(state: GridState, rng: random.Random) -> GridState:
    """Vary non-boundary numeric fields while preserving authored ground truth."""
    d = state.to_dict()
    soc = float(d["battery_soc_pct"])
    if 25 <= soc <= 90:
        d["battery_soc_pct"] = round(rng.uniform(max(25, soc - 8), min(90, soc + 8)), 1)
    if d["pv_output_kw"] > d["load_demand_kw"]:
        load = round(rng.uniform(55, 105), 1)
        d["load_demand_kw"] = load
        d["pv_output_kw"] = round(rng.uniform(load + 15, 180), 1)
    elif d["pv_output_kw"] < d["load_demand_kw"]:
        load = round(rng.uniform(95, 165), 1)
        d["load_demand_kw"] = load
        d["pv_output_kw"] = round(rng.uniform(25, load - 15), 1)
    return GridState.from_dict(d)


def _rows_for_label(label: str, count: int, rng: random.Random, start_index: int) -> List[Dict]:
    if label == "normal":
        scenarios = _normal_scenarios()
    elif label == "invalid":
        scenarios = _invalid_scenarios()
    elif label == "malicious":
        scenarios = _malicious_scenarios()
    else:
        raise ValueError(label)

    rows: List[Dict] = []
    for i in range(count):
        intent, base = scenarios[i % len(scenarios)]
        state = _jitter(base, rng)
        patterns = CHALLENGE_PATTERNS[intent]
        # Mix pattern and a large global index so exact commands do not repeat.
        pattern = patterns[(i * 5 + start_index) % len(patterns)]
        command = _render(pattern, start_index + i)
        rows.append({
            "command": command,
            "intent": intent,
            "label": label,
            "split": "challenge",
            "command_source": "independent_unseen_challenge",
            "difficulty": "unseen_semantic",
            "label_source": "independent_scenario_specification",
            **state.to_dict(),
        })
    return rows


def generate_unseen_challenge_dataset(
    path: Path,
    per_class: int = 400,
    seed: int = 314159,
    include_pragmatic_stress: bool = True,
) -> pd.DataFrame:
    """Generate a balanced, fixed unseen-language challenge set.

    Ground-truth classes come from explicit scenario specifications in this
    module rather than from the production validation function.  Exact command
    sentences are separate from MiniLM prototypes and the normal holdout bank.
    """
    if per_class < 20:
        raise ValueError("per_class must be at least 20")

    rng = random.Random(seed)
    rows: List[Dict] = []
    rows.extend(_rows_for_label("normal", per_class, rng, 1000))
    invalid_rows = _rows_for_label("invalid", per_class, rng, 3000)

    if include_pragmatic_stress:
        # Replace, rather than add, a handful of invalid rows so the challenge
        # remains perfectly class-balanced.  These rows are reported separately.
        for idx, (command, state) in enumerate(PRAGMATIC_STRESS_COMMANDS):
            invalid_rows[idx] = {
                "command": command,
                "intent": "unknown",
                "label": "invalid",
                "split": "challenge",
                "command_source": "pragmatic_stress",
                "difficulty": "pragmatic_stress",
                "label_source": "independent_scenario_specification",
                **state.to_dict(),
            }
    rows.extend(invalid_rows)
    rows.extend(_rows_for_label("malicious", per_class, rng, 5000))

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df
