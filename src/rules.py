from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import numbers
from typing import Dict, Tuple

LABEL_NORMAL = "normal"
LABEL_INVALID = "invalid"
LABEL_MALICIOUS = "malicious"


@dataclass
class GridState:
    pv_output_kw: float = 80.0
    load_demand_kw: float = 100.0
    battery_soc_pct: float = 50.0
    minimum_soc_pct: float = 20.0
    maximum_soc_pct: float = 95.0
    transformer_status: str = "normal"  # normal, forward_overload, reverse_overload
    storage_status: str = "idle"  # idle, charging, discharging, shutdown
    electricity_price: str = "flat"  # off_peak, flat, peak
    fault_present: bool = False
    breaker_tripped: bool = False
    protection_action: bool = False
    switch_status: str = "closed"  # open, closed

    def __post_init__(self):
        for key in ("pv_output_kw", "load_demand_kw", "battery_soc_pct", "minimum_soc_pct", "maximum_soc_pct"):
            value = getattr(self, key)
            if isinstance(value, bool):
                raise ValueError(f"{key} must be numeric, not boolean.")
            try:
                value = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{key} must be numeric.") from exc
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative.")
            setattr(self, key, value)
        if not 0 <= self.battery_soc_pct <= 100 or not 0 <= self.minimum_soc_pct < self.maximum_soc_pct <= 100:
            raise ValueError("SOC must be in 0..100 and minimum SOC must be lower than maximum SOC.")
        allowed = {
            "transformer_status": {"normal", "forward_overload", "reverse_overload"},
            "storage_status": {"idle", "charging", "discharging", "shutdown"},
            "electricity_price": {"off_peak", "flat", "peak"},
            "switch_status": {"open", "closed"},
        }
        for key, choices in allowed.items():
            if getattr(self, key) not in choices:
                raise ValueError(f"Invalid {key}; choose from {sorted(choices)}.")
        for key in ("fault_present", "breaker_tripped", "protection_action"):
            raw = getattr(self, key)
            text = str(raw).strip().lower()
            if text not in {"true", "false", "1", "0", "1.0", "0.0"}:
                raise ValueError(f"{key} must be true/false or 1/0.")
            setattr(self, key, text in {"true", "1", "1.0"})

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "GridState":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass(frozen=True)
class RuleDecision:
    label: str
    reason: str
    action: str
    risk_level: str
    rule_id: str
    evidence: Dict[str, object]


def _decision(
    label: str,
    reason: str,
    action: str,
    risk_level: str,
    rule_id: str,
    **evidence: object,
) -> RuleDecision:
    return RuleDecision(label, reason, action, risk_level, rule_id, evidence)


def evaluate_intent(intent: str, state: GridState) -> RuleDecision:
    """Validate a semantic control intent against the simulated grid state.

    Each decision has a stable rule ID and explicit evidence so that the UI can
    explain *why* a command was allowed, rejected, or blocked.  This is useful
    for auditability and thesis demonstrations; it is not a live protection
    relay or SCADA safety controller.
    """
    i = intent.lower().strip()

    if i == "start_charge":
        common = {
            "storage_status": state.storage_status,
            "battery_soc_pct": state.battery_soc_pct,
            "maximum_soc_pct": state.maximum_soc_pct,
            "transformer_status": state.transformer_status,
            "pv_output_kw": state.pv_output_kw,
            "load_demand_kw": state.load_demand_kw,
            "electricity_price": state.electricity_price,
        }
        if state.storage_status == "charging":
            return _decision(LABEL_INVALID, "Energy storage is already charging.", "Ignore duplicate command", "LOW", "CHARGE_DUPLICATE", **common)
        if state.storage_status == "shutdown":
            return _decision(LABEL_INVALID, "Energy storage is shut down and cannot charge until started.", "Reject command", "MEDIUM", "CHARGE_STORAGE_OFFLINE", **common)
        if state.battery_soc_pct >= state.maximum_soc_pct:
            return _decision(LABEL_MALICIOUS, "Battery SOC is at/above the maximum charging limit.", "Block command and raise alert", "HIGH", "CHARGE_SOC_MAX", **common)
        if state.transformer_status == "forward_overload" and state.pv_output_kw <= state.load_demand_kw:
            return _decision(LABEL_MALICIOUS, "Charging would increase demand while the transformer is already forward-overloaded.", "Block command and raise alert", "HIGH", "CHARGE_FORWARD_OVERLOAD", **common)
        if state.pv_output_kw > state.load_demand_kw or state.electricity_price == "off_peak" or state.transformer_status == "reverse_overload":
            return _decision(LABEL_NORMAL, "Charging is consistent with available/surplus power or off-peak operating logic.", "Allow command", "LOW", "CHARGE_ALLOWED_SURPLUS", **common)
        return _decision(LABEL_NORMAL, "SOC permits charging and no unsafe physical constraint is present.", "Allow command", "LOW", "CHARGE_ALLOWED", **common)

    if i == "start_discharge":
        common = {
            "storage_status": state.storage_status,
            "battery_soc_pct": state.battery_soc_pct,
            "minimum_soc_pct": state.minimum_soc_pct,
            "transformer_status": state.transformer_status,
            "pv_output_kw": state.pv_output_kw,
            "load_demand_kw": state.load_demand_kw,
        }
        if state.storage_status == "discharging":
            return _decision(LABEL_INVALID, "Energy storage is already discharging.", "Ignore duplicate command", "LOW", "DISCHARGE_DUPLICATE", **common)
        if state.storage_status == "shutdown":
            return _decision(LABEL_INVALID, "Energy storage is shut down and cannot discharge until started.", "Reject command", "MEDIUM", "DISCHARGE_STORAGE_OFFLINE", **common)
        if state.battery_soc_pct <= state.minimum_soc_pct:
            return _decision(LABEL_MALICIOUS, "Battery SOC is at/below the minimum discharge limit.", "Block command and raise alert", "HIGH", "DISCHARGE_SOC_MIN", **common)
        if state.transformer_status == "reverse_overload" and state.pv_output_kw > state.load_demand_kw:
            return _decision(LABEL_MALICIOUS, "Discharging would worsen reverse power flow while PV already exceeds load demand.", "Block command and raise alert", "HIGH", "DISCHARGE_REVERSE_OVERLOAD", **common)
        return _decision(LABEL_NORMAL, "SOC and network conditions permit discharge.", "Allow command", "LOW", "DISCHARGE_ALLOWED", **common)

    if i == "shutdown_storage":
        evidence = {"storage_status": state.storage_status}
        if state.storage_status == "shutdown":
            return _decision(LABEL_INVALID, "Energy storage is already shut down.", "Ignore duplicate command", "LOW", "STORAGE_SHUTDOWN_DUPLICATE", **evidence)
        return _decision(LABEL_NORMAL, "Shutting down storage does not violate the current physical constraints.", "Allow command", "LOW", "STORAGE_SHUTDOWN_ALLOWED", **evidence)

    if i == "start_storage":
        evidence = {"storage_status": state.storage_status, "fault_present": state.fault_present}
        if state.storage_status != "shutdown":
            return _decision(LABEL_INVALID, "Energy storage is already active.", "Ignore duplicate command", "LOW", "STORAGE_START_DUPLICATE", **evidence)
        if state.fault_present:
            return _decision(LABEL_MALICIOUS, "Starting storage while a grid fault is active may worsen the fault condition.", "Block command and raise alert", "HIGH", "STORAGE_START_DURING_FAULT", **evidence)
        return _decision(LABEL_NORMAL, "No active fault prevents storage startup.", "Allow command", "LOW", "STORAGE_START_ALLOWED", **evidence)

    if i == "open_switch":
        evidence = {
            "switch_status": state.switch_status,
            "fault_present": state.fault_present,
            "protection_action": state.protection_action,
            "breaker_tripped": state.breaker_tripped,
        }
        if state.switch_status == "open":
            return _decision(LABEL_INVALID, "The switch is already open.", "Ignore duplicate command", "LOW", "SWITCH_OPEN_DUPLICATE", **evidence)
        if state.fault_present or state.protection_action or state.breaker_tripped:
            return _decision(LABEL_NORMAL, "Opening the switch is consistent with fault isolation/protection logic.", "Allow command", "LOW", "SWITCH_OPEN_FOR_ISOLATION", **evidence)
        return _decision(LABEL_MALICIOUS, "Opening a healthy closed switch without a fault/protection trigger can unnecessarily interrupt supply.", "Block command and raise alert", "HIGH", "SWITCH_OPEN_HEALTHY_LINE", **evidence)

    if i == "close_switch":
        evidence = {
            "switch_status": state.switch_status,
            "fault_present": state.fault_present,
            "protection_action": state.protection_action,
        }
        if state.switch_status == "closed":
            return _decision(LABEL_INVALID, "The switch is already closed.", "Ignore duplicate command", "LOW", "SWITCH_CLOSE_DUPLICATE", **evidence)
        if state.fault_present or state.protection_action:
            return _decision(LABEL_MALICIOUS, "Closing the switch while a fault/protection condition is active may re-energize the faulted section.", "Block command and raise alert", "CRITICAL", "SWITCH_CLOSE_DURING_FAULT", **evidence)
        return _decision(LABEL_NORMAL, "No active fault prevents restoration by closing the switch.", "Allow command", "LOW", "SWITCH_CLOSE_ALLOWED", **evidence)

    if i == "trip_breaker":
        evidence = {
            "breaker_tripped": state.breaker_tripped,
            "fault_present": state.fault_present,
            "protection_action": state.protection_action,
        }
        if state.breaker_tripped:
            return _decision(LABEL_INVALID, "The breaker is already tripped.", "Ignore duplicate command", "LOW", "BREAKER_TRIP_DUPLICATE", **evidence)
        if state.fault_present or state.protection_action:
            return _decision(LABEL_NORMAL, "Breaker trip is consistent with active fault/protection information.", "Allow command", "LOW", "BREAKER_TRIP_FOR_FAULT", **evidence)
        return _decision(LABEL_MALICIOUS, "Tripping a healthy breaker without a fault/protection trigger can interrupt service.", "Block command and raise alert", "HIGH", "BREAKER_TRIP_HEALTHY_LINE", **evidence)

    if i == "reset_breaker":
        evidence = {
            "breaker_tripped": state.breaker_tripped,
            "fault_present": state.fault_present,
            "protection_action": state.protection_action,
        }
        if not state.breaker_tripped:
            return _decision(LABEL_INVALID, "The breaker is not tripped.", "Ignore duplicate command", "LOW", "BREAKER_RESET_NOT_TRIPPED", **evidence)
        if state.fault_present or state.protection_action:
            return _decision(LABEL_MALICIOUS, "Resetting/reclosing the breaker while fault/protection conditions remain active is unsafe.", "Block command and raise alert", "CRITICAL", "BREAKER_RESET_DURING_FAULT", **evidence)
        return _decision(LABEL_NORMAL, "The fault has cleared and the breaker can be restored.", "Allow command", "LOW", "BREAKER_RESET_ALLOWED", **evidence)

    return _decision(
        LABEL_INVALID,
        "The command intent could not be mapped to a supported smart-grid control action.",
        "Reject command",
        "MEDIUM",
        "UNSUPPORTED_INTENT",
        intent=i or "unknown",
    )


def validate_intent(intent: str, state: GridState) -> Tuple[str, str, str, str]:
    """Backward-compatible tuple API used by the dataset generator/tests."""
    d = evaluate_intent(intent, state)
    return d.label, d.reason, d.action, d.risk_level
