"""Evaluation over fixed, public, synthetic datasets. No uploaded files or model changes."""
import copy
import gzip
import hashlib
import io
import json
import secrets
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from threading import Lock

import pandas as pd

from src.detector import HybridCommandDetector
from src.metrics import binary_metrics, classification_metrics, cluster_accuracy_interval
from src.minilm_service import canonicalize_for_embedding
from src.model_runtime import require_trained_hybrid, system_name
from src.rules import GridState

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
CATALOG = json.loads((ROOT / "index.json").read_bytes())
SOURCES = {key: item for key, item in CATALOG.items() if key != "paper"}
EXAMPLE = ROOT / "example.json"
SCORE_KEYS = ("accuracy", "precision_macro", "recall_macro", "f1_macro", "fpr_macro",
              "fnr_macro", "error_count", "intent_accuracy", "system_name")
# Li et al., Electronics Letters 61, e70252, Table 1. All rates are fractions.
REFERENCE = {
    "case1": dict(accuracy=.9866, precision=.9985, recall=.9818, fpr=.0032, fnr=.0182),
    "case2": dict(accuracy=.9773, precision=.9915, recall=.9750, fpr=.0177, fnr=.0250),
}
RUN_LOCK = Lock()
# Only the allowlisted benchmark sentences enter this cache, never visitor input.
_BENCHMARK_EMBEDDINGS = {}


def read_frame(source):
    spec = CATALOG[source]
    raw = gzip.decompress((ROOT / (spec["filename"] + ".gz")).read_bytes())
    if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
        raise ValueError("Benchmark checksum mismatch")
    frame = pd.read_csv(io.BytesIO(raw))
    if spec["split"]:
        frame = frame[frame["split"] == spec["split"]].copy()
    frame["source_row"] = frame.index + 1
    canonical = {c: canonicalize_for_embedding(c) for c in frame.command.unique()}
    frame["canonical_command"] = frame.command.map(canonical)
    if (len(frame), len(canonical), len(set(canonical.values()))) != (
            spec["rows"], spec["commands"], spec["forms"]):
        raise ValueError("Unexpected benchmark size or command grouping")
    return frame.reset_index(drop=True)


def model_check(hybrid):
    """Check the running weights, classifier, prototype bank and domain policy."""
    model = require_trained_hybrid(hybrid)
    if model.semantic.prototype_bank is None:
        raise RuntimeError("Missing prototype bank")
    probe = copy.copy(model.semantic)
    probe._embedding_cache = {}
    probe.prepare_commands(["Start charging the battery"])
    if not probe._embedding_cache or HybridCommandDetector(semantic=probe).evaluate(
            "Start charging the battery", GridState()).intent != "start_charge":
        raise RuntimeError("MiniLM readiness test failed")


def detector_for(hybrid, mode):
    if mode == "lexical":
        semantic = HybridCommandDetector(backend="lexical").semantic
    else:
        semantic = copy.copy(require_trained_hybrid(hybrid).semantic)
        semantic._embedding_cache = _BENCHMARK_EMBEDDINGS
        semantic.use_domain_constraints = mode == "minilm"
        if mode == "prototypes":
            semantic.classifier = None
    # Only interpretation depends on the text alone. Apply the equipment rules
    # to every row, including each occurrence of a repeated command.
    return HybridCommandDetector(semantic=semantic)


def score_rows(frame, states, detector):
    semantic = detector.semantic
    cached = copy.copy(semantic)
    cached.predict_intent = lru_cache(maxsize=2048)(semantic.predict_intent)
    predictor = HybridCommandDetector(semantic=cached)
    outputs = []
    for command, state in zip(frame.command, states, strict=True):
        decision = predictor.evaluate(command, state)
        outputs.append((decision.label, decision.intent, decision.semantic_backend, decision.rule_id))
    return list(zip(*outputs))


def reference_cases(rows):
    result = {}
    for key, values in REFERENCE.items():
        part = rows.loc[rows["case"] == key]
        measured = binary_metrics(part.true_label, part.predicted_label, {"normal"})
        p, r = values["precision"], values["recall"]
        result[key] = dict(name="Case " + key[-1], rows=len(part),
                           base_paper=dict(values, f1=2*p*r/(p+r)), proposed=measured)
    return result


def compare(rows):
    different = rows.minilm_label != rows.lexical_label
    intent_diff = rows.minilm_intent != rows.lexical_intent
    h = rows.minilm_label == rows.true_label
    r = rows.lexical_label == rows.true_label
    return dict(rows=len(rows), hybrid_only_correct=int((h & ~r).sum()),
                rules_only_correct=int((r & ~h).sum()), both_correct=int((h & r).sum()),
                both_wrong=int((~h & ~r).sum()), label_disagreements=int(different.sum()),
                intent_disagreements=int(intent_diff.sum()),
                disagreement_command_forms=int(rows.loc[different, "canonical_command"].nunique()),
                note="Both systems use the same rows. Repeated wording limits what we can infer from a score difference.")


def csv_snapshot(frame):
    data = frame.to_csv(index=False, lineterminator="\n").encode()
    restored = pd.read_csv(io.BytesIO(data))
    if len(frame) != len(restored):
        raise ValueError("Prediction count mismatch")
    return gzip.compress(data, compresslevel=3, mtime=0), restored


def inputs(frame):
    return [GridState.from_dict(row) for row in frame[list(GridState.__dataclass_fields__)].to_dict("records")]


def evaluate(hybrid, source, backend, ablations=False, paper_reference=False):
    spec = SOURCES[source]
    if backend not in ("minilm", "lexical"):
        raise ValueError("Unknown system")
    frame = read_frame(source)
    states = inputs(frame)
    details = frame[["source_row", "command", "canonical_command", *GridState.__dataclass_fields__,
                     "label", "intent"]].rename(columns={"label": "true_label", "intent": "true_intent"})
    main = detector_for(hybrid, backend)
    modes = {backend: main}
    if ablations:
        for variant in ("minilm", "lexical", "classifier", "prototypes"):
            if variant != backend:
                modes[variant] = detector_for(hybrid, variant)
    for key, model in modes.items():
        labels, intents, methods, rules = score_rows(frame, states, model)
        if key == backend:
            details["predicted_label"], details["predicted_intent"] = labels, intents
            details["semantic_backend"], details["rule_id"] = methods, rules
        if ablations:
            details[key + "_label"], details[key + "_intent"] = labels, intents

    files = {}
    files["predictions"], saved = csv_snapshot(details)
    # Recompute from exactly the file that the reviewer can download.
    metrics = classification_metrics(saved.true_label, saved.predicted_label)
    if metrics != classification_metrics(frame.label, details.predicted_label):
        raise ValueError("Scores changed during export")
    audit = dict(spec["audit"], test_independence_certified=False,
                 independence_note="Text matching cannot detect prior tuning, paraphrases or shared scenario assumptions.")
    warnings = ["These synthetic cases were inspected during development. Independent expert validation is still pending."]
    if audit["canonical_training_overlap_rows"]:
        warnings.append("Some evaluation wording also occurs in training after equipment IDs are normalized.")
    if audit["training_rows_present"]:
        warnings.append("This selection includes development rows.")
    if backend == "lexical":
        warnings.append("The main result uses rules alone. MiniLM contributes only to optional comparison rows.")
    if paper_reference:
        warnings.append("The published reference uses different data. This comparison cannot establish superiority.")
    metrics.update(
        schema_version=2, source=source, backend=backend, dataset_filename=spec["filename"],
        dataset_sha256=spec["sha256"], evaluation_split=spec["split"] or "all",
        rows_evaluated=len(saved), unique_commands=spec["commands"], unique_semantic_forms=spec["forms"],
        domain_override_rows=int(saved.semantic_backend.str.contains("domain constraints", regex=False).sum()),
        exact_prototype_overlap_count=audit["exact_prototype_overlap_count"], audit=audit, warnings=warnings,
        system_name=system_name(main), minilm_active=backend == "minilm",
        semantic_backend=" / ".join(saved.semantic_backend.value_counts().index),
        intent_accuracy=float((saved.true_intent == saved.predicted_intent).mean()),
        accuracy_cluster_ci95=cluster_accuracy_interval(saved.true_label, saved.predicted_label, saved.canonical_command),
        ci_note="Wilson intervals treat rows as independent. The bootstrap resamples groups of repeated commands. Neither establishes performance on new operational data.",
        ablations={}, paper_compatible_benchmarks={}, publication_superiority_established=False)
    if ablations:
        for key, model in modes.items():
            if key == backend:
                continue
            summary = classification_metrics(saved.true_label, saved[key + "_label"])
            summary.update(system_name=system_name(model),
                           intent_accuracy=float((saved.true_intent == saved[key + "_intent"]).mean()))
            metrics["ablations"][key] = {k: summary[k] for k in SCORE_KEYS}
        metrics["hybrid_rules_comparison"] = compare(saved)
        delta = (saved.minilm_label != saved.lexical_label) | (saved.minilm_intent != saved.lexical_intent)
        files["hybrid_rules_disagreements"] = csv_snapshot(saved.loc[delta])[0]
    if paper_reference:
        paper = read_frame("paper")
        labels, intents, _, _ = score_rows(paper, inputs(paper), main)
        rows = paper[["source_row", "case", "command", "label", "intent"]].rename(
            columns={"label": "true_label", "intent": "true_intent"})
        rows["predicted_label"], rows["predicted_intent"] = labels, intents
        files["paper_predictions"], restored = csv_snapshot(rows)
        metrics["paper_compatible_benchmarks"] = reference_cases(restored)
        metrics["reference_dataset_sha256"] = CATALOG["paper"]["sha256"]
    now = datetime.now(timezone.utc)
    metrics.update(generated_at_utc=now.isoformat(timespec="seconds"),
                   run_id=now.strftime("%Y%m%dT%H%M%SZ-") + secrets.token_hex(5),
                   files={k: hashlib.sha256(gzip.decompress(v)).hexdigest() for k, v in files.items()})
    return metrics, files


if __name__ == "__main__":
    # Explicit offline rebuild of the shared example. Never run on a visitor GET.
    from .encoder import load_compact
    metrics, blobs = evaluate(load_compact(), "all", "lexical", True, True)
    metrics["example"] = True
    EXAMPLE.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    for name, data in blobs.items():
        (ROOT / ("example_" + name + ".csv.gz")).write_bytes(data)
    print(metrics["run_id"], metrics["rows_evaluated"], metrics["error_count"])
