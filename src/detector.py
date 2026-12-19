from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Dict, List, Tuple

from .minilm_service import MiniLMService
from .rules import GridState, LABEL_INVALID, evaluate_intent


@dataclass
class DetectionResult:
    command: str
    intent: str
    semantic_confidence: float
    semantic_margin: float
    semantic_backend: str
    alternative_intents: List[Tuple[str, float]]
    label: str
    reason: str
    action: str
    risk_level: str
    rule_id: str
    evidence: Dict[str, object]
    timestamp_utc: str

    def to_dict(self) -> Dict:
        return asdict(self)


class HybridCommandDetector:
    """Two-stage detector: semantic intent mapping + transparent grid rules."""

    MIN_SIMILARITY = 0.30
    MIN_CLASSIFIER_CONFIDENCE = 0.45
    CLASSIFIER_MARGIN = 0.08
    AMBIGUITY_MARGIN = 0.02
    AMBIGUITY_MAX_SIMILARITY = 0.60

    def __init__(self, semantic=None, **semantic_options):
        self.semantic = semantic or MiniLMService(**semantic_options)

    def evaluate(self, command: str, state: GridState) -> DetectionResult:
        # Validate even states mutated after construction.
        state = GridState.from_dict(state.to_dict())
        pred = self.semantic.predict_intent(command)

        domain_locked = pred.domain_confidence >= 0.95 and pred.intent != "unknown"
        classifier_backend = "intent classifier" in pred.backend
        if classifier_backend:
            thresholds = getattr(self.semantic, 'classifier_meta', {}).get('selective_thresholds', {})
            ambiguous = (
                not domain_locked
                and (pred.confidence < thresholds.get('confidence', .80) or pred.margin < thresholds.get('margin', .20))
            )
        else:
            prototype_thresholds = getattr(self.semantic, 'prototype_meta', {}).get('selective_thresholds')
            ambiguous = (
                pred.backend.startswith("MiniLM")
                and not domain_locked
                and pred.confidence < self.AMBIGUITY_MAX_SIMILARITY
                and pred.margin < self.AMBIGUITY_MARGIN
            )
            if prototype_thresholds and not domain_locked:
                ambiguous = pred.confidence < prototype_thresholds['confidence'] or pred.margin < prototype_thresholds['margin']

        if pred.intent == "unknown" or ((pred.confidence < self.MIN_SIMILARITY) and not domain_locked and not classifier_backend) or ambiguous:
            label, reason, action, risk = (
                LABEL_INVALID,
                "The command is ambiguous or outside the supported command vocabulary.",
                "Reject command and request clarification",
                "MEDIUM",
            )
            rule_id = "SEMANTIC_UNCERTAIN"
            evidence = {
                "semantic_similarity": round(pred.confidence, 4),
                "top_intent_margin": round(pred.margin, 4),
                "domain_constraint": pred.domain_evidence or "none",
            }
        else:
            decision = evaluate_intent(pred.intent, state)
            label, reason, action, risk = (
                decision.label,
                decision.reason,
                decision.action,
                decision.risk_level,
            )
            rule_id = decision.rule_id
            evidence = dict(decision.evidence)
            if pred.domain_evidence:
                evidence["domain_constraint"] = pred.domain_evidence

        evidence['interpretation_basis'] = 'explicit language rule' if domain_locked else ('calibrated classifier' if classifier_backend else pred.backend)
        evidence['score_scope'] = 'Intent confidence only; this is not a probability of grid safety or maliciousness.'

        return DetectionResult(
            command=command,
            intent=pred.intent,
            semantic_confidence=round(pred.confidence, 4),
            semantic_margin=round(pred.margin, 4),
            semantic_backend=pred.backend,
            alternative_intents=[(name, round(score, 4)) for name, score in pred.alternatives],
            label=label,
            reason=reason,
            action=action,
            risk_level=risk,
            rule_id=rule_id,
            evidence=evidence,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
        )
