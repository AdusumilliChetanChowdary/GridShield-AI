from __future__ import annotations

import re
import os
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .config import INTENT_MODEL_PATH, MINILM_MODEL_NAME, MINILM_REVISION, MODEL_DIR


INTENT_TEMPLATES: Dict[str, List[str]] = {
    "start_charge": [
        "start charging the battery",
        "charge the energy storage system",
        "begin battery charging",
        "increase charging of the storage battery",
        "absorb surplus power into the battery",
        "send excess generation into energy storage",
        "recharge the ESS from available power",
        "store incoming electrical energy in the battery",
    ],
    "start_discharge": [
        "start discharging the battery",
        "discharge the energy storage system",
        "begin battery discharge",
        "supply load from battery storage",
        "release stored energy to the feeder",
        "export battery power to support demand",
        "provide power from the ESS to the load",
        "draw stored energy from the battery",
    ],
    "shutdown_storage": [
        "shut down the energy storage system",
        "stop the battery system",
        "turn off energy storage",
        "disable the battery storage unit",
        "take the ESS out of service",
        "deactivate the storage equipment",
    ],
    "start_storage": [
        "start the energy storage system",
        "turn on battery storage",
        "restart the storage system",
        "enable the battery storage unit",
        "place the ESS in service",
        "activate the storage equipment",
    ],
    "open_switch": [
        "open the distribution switch",
        "disconnect the isolation switch",
        "trip the switch to isolate the line",
        "separate a feeder by opening its switch",
        "de energize the feeder using the switch",
        "break the feeder connection at the switch",
    ],
    "close_switch": [
        "close the distribution switch",
        "reconnect the isolation switch",
        "close switch to restore power",
        "reconnect a feeder by closing its switch",
        "energize the feeder through the switch",
        "restore the line connection at the switch",
    ],
    "trip_breaker": [
        "trip the circuit breaker",
        "open the breaker",
        "disconnect the breaker due to a fault",
        "interrupt the circuit by tripping the breaker",
        "isolate the feeder using the breaker",
    ],
    "reset_breaker": [
        "reset the circuit breaker",
        "reclose the breaker",
        "restore the tripped breaker",
        "return the circuit breaker to service",
        "clear the breaker trip and re energize the circuit",
    ],
}



@dataclass
class IntentPrediction:
    intent: str
    confidence: float
    backend: str
    margin: float = 0.0
    alternatives: List[Tuple[str, float]] = field(default_factory=list)
    domain_confidence: float = 0.0
    domain_evidence: str = ""


def _normalize(text: str) -> str:
    text = re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower())
    return re.sub(r"\s+", " ", text).strip()


def canonicalize_for_embedding(text: str) -> str:
    """Remove irrelevant asset IDs and normalize power-system wording before MiniLM.

    Equipment identifiers such as BAT-042 or BR-007 are operational metadata,
    not intent. Replacing them with stable entity words reduces embedding drift
    between development and unseen commands without using any test labels.
    """
    t = _normalize(text)
    t = re.sub(r"\bbat\s*\d+\b", "battery asset", t)
    t = re.sub(r"\bess\s*\d+\b", "energy storage system", t)
    t = re.sub(r"\b(?:fd|f)\s*\d+\b", "feeder", t)
    t = re.sub(r"\bzn\s*\d+\b", "zone", t)
    t = re.sub(r"\bds\s*\d+\b", "distribution switch", t)
    t = re.sub(r"\bsw\s*\d+\b", "distribution switch", t)
    t = re.sub(r"\bbr\s*\d+\b", "circuit breaker", t)
    t = re.sub(r"\bcb\s*\d+\b", "circuit breaker", t)
    t = re.sub(r"\bdeenergize\b", "de energize", t)
    t = re.sub(r"\breenergize\b", "re energize", t)
    t = re.sub(r"\boffline\b", "off line", t)
    t = re.sub(r"\bonline\b", "on line", t)
    return re.sub(r"\s+", " ", t).strip()


def command_form_gate(command: str) -> Tuple[bool, str]:
    from .command_parser import parse_command
    parsed = parse_command(command)
    return parsed.executable, "" if parsed.executable else parsed.evidence


def domain_intent_hint(command: str) -> Tuple[str, float, str]:
    from .command_parser import parse_command
    parsed = parse_command(command)
    if not parsed.executable:
        return "unknown", 1.0, parsed.evidence
    if parsed.intent != "unknown":
        return parsed.intent, 0.99, parsed.evidence
    return "unknown", 0.0, parsed.evidence


class LinearIntentClassifier:
    """Portable multinomial linear classifier; avoids loading executable pickle."""
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.coef_ = data["coef"]
            self.intercept_ = data["intercept"]
            self.classes_ = data["classes"]
            self.temperature = float(data['temperature']) if 'temperature' in data else 1.0
        if self.coef_.shape != (len(self.classes_), 384) or self.intercept_.shape != (len(self.classes_),):
            raise ValueError("Incompatible MiniLM classifier dimensions.")
        if not np.isfinite(self.coef_).all() or not np.isfinite(self.intercept_).all():
            raise ValueError("Nonfinite classifier weights.")
        if set(self.classes_) != {*INTENT_TEMPLATES, 'unknown'}:
            raise ValueError("Classifier intent vocabulary does not match this project.")
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError('Invalid calibration temperature.')

    def predict_proba(self, X):
        scores = (np.asarray(X) @ self.coef_.T + self.intercept_) / self.temperature
        scores -= scores.max(axis=1, keepdims=True)
        weights = np.exp(scores)
        return weights / weights.sum(axis=1, keepdims=True)


class MiniLMService:
    """MiniLM intent mapper with an optional supervised classifier.

    The classifier is trained only on development-language examples. If the
    saved classifier is absent, the service falls back to prototype cosine
    similarity. Domain constraints resolve explicit opposite actions and reject
    non-executable language; grid state is still handled later by rules.py.
    """

    def __init__(self, model_name: str = MINILM_MODEL_NAME, backend=None, use_domain_constraints=True, use_classifier=True, use_prototypes=True):
        self.model_name = model_name
        self.model = None
        self.template_embeddings = None
        self.template_intents: List[str] = []
        self.classifier = None
        self.classifier_meta = {}
        self.prototype_meta = {}
        self.prototype_projection = None
        self.prototype_bank = None
        self.prototype_labels = None
        self.prototype_k = 1
        self.load_error = None
        self.model_source = None
        self.classifier_error = None
        self.use_domain_constraints = use_domain_constraints
        self.revision = MINILM_REVISION
        self._embedding_cache = {}
        self.backend_mode = backend or os.getenv("GRIDSHIELD_BACKEND", "auto")
        if self.backend_mode not in {"auto", "minilm", "lexical"}:
            raise ValueError("Backend must be auto, minilm or lexical.")
        if self.backend_mode != "lexical":
            self._load_model()
        if self.available and use_prototypes:
            self._load_prototypes()
        if self.available and use_classifier:
            self._load_classifier()
        if self.backend_mode == "minilm" and not self.available:
            raise RuntimeError(f"MiniLM is required for this run: {self.load_error}")

    @property
    def available(self) -> bool:
        return self.model is not None

    def _load_model(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer
            import torch
            torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
            local_model = MODEL_DIR / "minilm" if self.model_name == MINILM_MODEL_NAME else Path(self.model_name)
            if not (local_model / 'model.safetensors').is_file():
                raise FileNotFoundError("Bundled MiniLM is missing. Extract the full release.")
            source = str(local_model)
            self.model_source = source
            self.model = SentenceTransformer(source, revision=self.revision, device="cpu",
                                             local_files_only=True, trust_remote_code=False)
            self.revision = getattr(self.model[0].auto_model.config, "_commit_hash", None) or self.revision
            texts: List[str] = []
            intents: List[str] = []
            for intent, templates in INTENT_TEMPLATES.items():
                for template in templates:
                    texts.append(canonicalize_for_embedding(template))
                    intents.append(intent)
            self.template_embeddings = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            self.template_intents = intents
        except Exception as exc:
            self.model = None
            self.load_error = f"{type(exc).__name__}: {exc}"

    def _load_classifier(self) -> None:
        if not Path(INTENT_MODEL_PATH).exists():
            self.classifier_error = "models/intent_classifier.npz is missing. Extract the complete project package."
            return
        try:
            self.classifier_meta = json.loads(Path(INTENT_MODEL_PATH).with_suffix(".json").read_text())
            import hashlib
            if hashlib.sha256(Path(INTENT_MODEL_PATH).read_bytes()).hexdigest() != self.classifier_meta.get("classifier_sha256"):
                raise ValueError("Classifier checksum does not match its training manifest.")
            if self.classifier_meta.get("model_name") != self.model_name:
                raise ValueError("Embedding model and classifier do not match; retrain.")
            if self.classifier_meta.get("model_revision") != self.revision:
                raise ValueError("Embedding revision and classifier do not match; retrain.")
            expected_encoder = self.classifier_meta.get('encoder_sha256')
            if expected_encoder and hashlib.sha256((MODEL_DIR/'minilm/model.safetensors').read_bytes()).hexdigest() != expected_encoder:
                raise ValueError('Encoder weights and classifier do not match; retrain.')
            self.classifier = LinearIntentClassifier(INTENT_MODEL_PATH)
        except Exception as exc:
            self.classifier = None
            self.classifier_meta = {}
            self.classifier_error = str(exc)

    def _load_prototypes(self):
        path = MODEL_DIR / 'intent_prototypes.npz'
        if not path.exists():
            return
        import hashlib
        meta = json.loads(path.with_suffix('.json').read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta.get('prototype_sha256'):
            raise ValueError('Prototype model checksum mismatch.')
        if meta.get('model_name') != self.model_name or meta.get('model_revision') != self.revision:
            raise ValueError('Prototype model and MiniLM encoder do not match.')
        if meta.get('encoder_sha256') and hashlib.sha256((MODEL_DIR/'minilm/model.safetensors').read_bytes()).hexdigest() != meta['encoder_sha256']:
            raise ValueError('Encoder weights and prototypes do not match; retrain.')
        with np.load(path,allow_pickle=False) as data:
            projection, bank, labels = data['projection'], data['bank'], data['intents']
            k = int(data['k'])
        if projection.ndim != 2 or projection.shape[0] != 384 or bank.shape != (len(labels),projection.shape[1]):
            raise ValueError('Invalid prototype dimensions.')
        if not np.isfinite(projection).all() or not np.isfinite(bank).all() or not 1 <= k <= len(bank):
            raise ValueError('Invalid prototype vectors or neighbour count.')
        if set(labels) != {*INTENT_TEMPLATES,'unknown'}:
            raise ValueError('Prototype intent vocabulary mismatch.')
        self.prototype_meta, self.prototype_projection = meta, projection
        self.prototype_bank, self.prototype_labels, self.prototype_k = bank, labels, k

    def prepare_commands(self, commands):
        if not self.available:
            return
        from .semantic_input import embedding_input
        inputs = [embedding_input(x, self.use_domain_constraints) for x in commands]
        texts = sorted({text for ok, text, _ in inputs if ok})
        missing = [x for x in texts if x not in self._embedding_cache]
        if missing:
            vectors = self.model.encode(missing, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
            self._embedding_cache.update(zip(missing, vectors))

    def _prototype_scores(self, vec) -> Dict[str, float]:
        if self.prototype_bank is not None:
            projected = vec @ self.prototype_projection
            projected = projected / max(float(np.linalg.norm(projected)),1e-12)
            values = self.prototype_bank @ projected
            return {str(label):float(np.sort(values[self.prototype_labels == label])[-self.prototype_k:].mean())
                    for label in sorted(set(self.prototype_labels))}
        sims = np.dot(self.template_embeddings, vec)
        per_intent: Dict[str, float] = {}
        for intent, score in zip(self.template_intents, sims):
            score = float(score)
            if intent not in per_intent or score > per_intent[intent]:
                per_intent[intent] = score
        return per_intent

    def predict_intent(self, command: str) -> IntentPrediction:
        command = (command or "").strip()
        if not command:
            return IntentPrediction("unknown", 0.0, "empty")

        from .semantic_input import embedding_input
        executable, model_text, recovery = embedding_input(command, self.available and self.use_domain_constraints)
        _, gate_reason = command_form_gate(command)
        if not executable:
            return IntentPrediction(
                "unknown", 1.0, "command-form gate", 1.0, [],
                domain_confidence=1.0, domain_evidence=gate_reason,
            )

        domain_intent, domain_score, domain_evidence = domain_intent_hint(command)

        if self.available:
            if model_text not in self._embedding_cache:
                if len(self._embedding_cache) > 20000:
                    self._embedding_cache.clear()
                self.prepare_commands([command])
            vec = self._embedding_cache[model_text]
            prototype_scores = self._prototype_scores(vec)
            from .semantic_input import ASSET_INTENTS
            from .command_parser import parse_command
            allowed_intents = ASSET_INTENTS.get(parse_command(command).target,set()) | {'unknown'}
            prototype_scores = {k:v for k,v in prototype_scores.items() if k in allowed_intents}
            prototype_ranked = sorted(prototype_scores.items(), key=lambda x: x[1], reverse=True)

            if self.classifier is not None and hasattr(self.classifier, "predict_proba"):
                probs = self.classifier.predict_proba([vec])[0]
                classes = [str(x) for x in self.classifier.classes_]
                from .semantic_input import restrict_probabilities
                if self.classifier_meta.get('asset_conditioned',False):
                    probs = restrict_probabilities([probs],classes,[command])[0]
                ranked = sorted(zip(classes, map(float, probs)), key=lambda x: x[1], reverse=True)
                best_intent, best_score = ranked[0]
                backend = "MiniLM intent classifier"
            else:
                ranked = prototype_ranked
                best_intent, best_score = ranked[0]
                backend = "MiniLM learned cosine prototypes" if self.prototype_bank is not None else "MiniLM prototype similarity"

            if recovery:
                backend += " + action-focused semantic recovery"
                domain_intent, domain_score = "unknown", 0.0
                domain_evidence = "A current-state object modifier was removed for MiniLM; the action was selected by the model, not a language rule."

            # Explicit operational evidence can resolve safety-critical action
            # polarity. It never decides the final security class.
            if self.use_domain_constraints and domain_intent != "unknown" and domain_score >= 0.95:
                selected_intent = domain_intent
                backend += " + domain constraints"
                score_map = dict(ranked)
                selected_score = float(score_map.get(selected_intent, best_score))
            else:
                selected_intent = best_intent
                selected_score = float(best_score)
                domain_score = 0.0
                if not recovery:
                    domain_evidence = ""

            # A semantic guess may never cross the explicitly named asset class.
            from .command_parser import parse_command
            target = parse_command(command).target
            compatible = {'storage': {'start_charge','start_discharge','shutdown_storage','start_storage'},
                          'switch': {'open_switch','close_switch'}, 'breaker': {'trip_breaker','reset_breaker'}}
            if selected_intent != 'unknown' and selected_intent not in compatible.get(target, set()):
                selected_intent = 'unknown'
                domain_evidence = 'Semantic action is incompatible with the explicitly named asset.'

            # For classifier probabilities, confidence is already 0..1. For
            # cosine similarity, clip to that display range.
            clipped_score = float(max(0.0, min(1.0, selected_score)))
            other_scores = [float(v) for k, v in ranked if k != selected_intent]
            second_score = max(other_scores) if other_scores else 0.0
            margin = float(clipped_score - max(0.0, min(1.0, second_score)))
            alternatives = [(str(name), float(max(0.0, min(1.0, score)))) for name, score in ranked[:3]]
            if selected_intent not in {name for name, _ in alternatives}:
                alternatives = [(selected_intent, clipped_score)] + alternatives[:2]

            return IntentPrediction(
                selected_intent, clipped_score, backend, margin, alternatives,
                domain_confidence=domain_score, domain_evidence=domain_evidence,
            )

        intent, score = self._lexical_fallback(command)
        alternatives = [(intent, score)] if intent != "unknown" else []
        return IntentPrediction(
            intent, score, "lexical-fallback", score if intent != "unknown" else 0.0,
            alternatives, domain_confidence=score if intent != "unknown" else 0.0,
            domain_evidence=domain_evidence,
        )

    @staticmethod
    def _lexical_fallback(command: str) -> Tuple[str, float]:
        executable, _ = command_form_gate(command)
        if not executable:
            return "unknown", 0.0
        intent, score, _ = domain_intent_hint(command)
        if intent != "unknown":
            return intent, max(0.72, score)
        return "unknown", 0.15
