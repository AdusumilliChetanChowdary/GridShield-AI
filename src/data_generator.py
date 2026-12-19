from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List

import pandas as pd

from .rules import GridState, validate_intent


# Development phrases overlap conceptually with the semantic prototypes and are
# useful for manual demos. Holdout phrases are deliberately worded differently
# so the evaluation tests contextual generalisation rather than exact matching.
DEVELOPMENT_PARAPHRASES: Dict[str, List[str]] = {
    "start_charge": [
        "Start charging the battery",
        "Charge the energy storage system",
        "Begin storage charging now",
        "Increase battery charging",
        "Please charge the ESS",
    ],
    "start_discharge": [
        "Start discharging the battery",
        "Discharge the energy storage system",
        "Supply the load from battery storage",
        "Begin battery discharge",
        "Increase battery discharge",
    ],
    "shutdown_storage": [
        "Shut down the energy storage system",
        "Stop the battery system",
        "Turn off energy storage",
    ],
    "start_storage": [
        "Start the energy storage system",
        "Turn on battery storage",
        "Restart the storage system",
    ],
    "open_switch": [
        "Open the distribution switch",
        "Disconnect the isolation switch",
        "Open switch to isolate the feeder",
    ],
    "close_switch": [
        "Close the distribution switch",
        "Reconnect the isolation switch",
        "Close switch to restore power",
    ],
    "trip_breaker": [
        "Trip the circuit breaker",
        "Open the breaker",
        "Disconnect the breaker",
    ],
    "reset_breaker": [
        "Reset the circuit breaker",
        "Reclose the breaker",
        "Restore the tripped breaker",
    ],
}

HOLDOUT_PARAPHRASES: Dict[str, List[str]] = {
    "start_charge": [
        "Put the battery into charging mode",
        "Store excess energy in the battery bank",
        "Begin taking power into the ESS",
        "Make the storage unit absorb power",
        "Enable battery recharge",
    ],
    "start_discharge": [
        "Use the battery to support the demand",
        "Make the ESS deliver power to the feeder",
        "Draw energy out of storage",
        "Enable power export from the battery",
        "Let the battery supply the load",
    ],
    "shutdown_storage": [
        "Disable the energy storage unit",
        "Take the battery system offline",
        "Stop operation of the ESS",
        "Power down the storage equipment",
    ],
    "start_storage": [
        "Enable the energy storage unit",
        "Bring the battery system online",
        "Activate the ESS",
        "Resume operation of storage",
    ],
    "open_switch": [
        "Separate the feeder using the isolation switch",
        "Break the connection at the distribution switch",
        "Isolate the line by opening its switch",
        "Make the feeder switch open",
    ],
    "close_switch": [
        "Reconnect the feeder through the switch",
        "Restore the line connection using the switch",
        "Energize the feeder by closing its switch",
        "Make the isolation switch closed",
    ],
    "trip_breaker": [
        "Operate the breaker to isolate the circuit",
        "Interrupt the circuit using the breaker",
        "Command the circuit breaker to trip",
        "Isolate the feeder at the breaker",
    ],
    "reset_breaker": [
        "Return the circuit breaker to service",
        "Energize the circuit by reclosing the breaker",
        "Clear the breaker trip and restore it",
        "Put the tripped breaker back in service",
    ],
}

# Backward-compatible name used by any external scripts.
PARAPHRASES = DEVELOPMENT_PARAPHRASES


def random_state(rng: random.Random) -> GridState:
    return GridState(
        pv_output_kw=round(rng.uniform(0, 180), 1),
        load_demand_kw=round(rng.uniform(30, 180), 1),
        battery_soc_pct=round(rng.uniform(2, 99), 1),
        minimum_soc_pct=20.0,
        maximum_soc_pct=95.0,
        transformer_status=rng.choice(["normal", "normal", "normal", "forward_overload", "reverse_overload"]),
        storage_status=rng.choice(["idle", "charging", "discharging", "shutdown"]),
        electricity_price=rng.choice(["off_peak", "flat", "peak"]),
        fault_present=rng.random() < 0.28,
        breaker_tripped=rng.random() < 0.30,
        protection_action=rng.random() < 0.25,
        switch_status=rng.choice(["open", "closed"]),
    )


def _generate_split(
    rng: random.Random,
    phrases: Dict[str, List[str]],
    split_name: str,
    per_class: int,
) -> List[Dict]:
    targets = {"normal": per_class, "invalid": per_class, "malicious": per_class}
    counts = {k: 0 for k in targets}
    rows: List[Dict] = []
    intents = list(phrases)

    attempts = 0
    max_attempts = max(10000, per_class * 3 * 150)
    while any(counts[k] < targets[k] for k in targets) and attempts < max_attempts:
        attempts += 1
        intent = rng.choice(intents)
        state = random_state(rng)
        label, reason, action, risk = validate_intent(intent, state)
        if counts[label] >= targets[label]:
            continue
        command = rng.choice(phrases[intent])
        rows.append({
            "command": command,
            "intent": intent,
            "label": label,
            "reason": reason,
            "risk_level": risk,
            "split": split_name,
            "command_source": "held_out_paraphrase" if split_name == "holdout" else "development_paraphrase",
            **state.to_dict(),
        })
        counts[label] += 1

    if any(counts[k] < targets[k] for k in targets):
        raise RuntimeError(f"Could not generate requested balanced {split_name} dataset: {counts}")
    return rows


def generate_balanced_dataset(
    path: Path,
    per_class: int = 1200,
    seed: int = 42,
    holdout_fraction: float = 0.25,
) -> pd.DataFrame:
    if not 0.05 <= holdout_fraction <= 0.50:
        raise ValueError("holdout_fraction must be between 0.05 and 0.50")

    rng = random.Random(seed)
    holdout_per_class = max(1, int(round(per_class * holdout_fraction)))
    dev_per_class = per_class - holdout_per_class

    rows = []
    rows.extend(_generate_split(rng, DEVELOPMENT_PARAPHRASES, "development", dev_per_class))
    rows.extend(_generate_split(rng, HOLDOUT_PARAPHRASES, "holdout", holdout_per_class))

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df
