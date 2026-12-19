"""Strict evaluation on complete datasets with explicit metric conventions."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import pandas as pd

from .detector import HybridCommandDetector
from .model_runtime import system_name
from .minilm_service import INTENT_TEMPLATES, _normalize, canonicalize_for_embedding
from .rules import GridState
from .metrics import LABELS, binary_metrics, classification_metrics, cluster_accuracy_interval, wilson_interval

GRID_COLUMNS = list(GridState.__dataclass_fields__)
BASE_PAPER_METRICS = {
    'case1': dict(accuracy=.9866, precision=.9985, recall=.9818, fpr=.0032, fnr=.0182),
    'case2': dict(accuracy=.9773, precision=.9915, recall=.9750, fpr=.0177, fnr=.0250),
}
for values in BASE_PAPER_METRICS.values():
    p, r = values['precision'], values['recall']
    values['f1'] = 2*p*r/(p+r)
CASE_DESCRIPTIONS = {'case1': 'PV and energy-storage control', 'case2': 'Fault handling and switching'}
RESEARCH_NOTE = (
    "These are author-designed synthetic scenarios, not the paper's original dataset. "
    "Table 1 is a published reference, not a rerun GloVe baseline. Numerical differences "
    "do not prove superiority. The original paper says its research data are not shared. "
    "A same-data baseline, independently reviewed labels and genuinely unseen scenarios "
    "are needed before a publication claim."
)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def _state_from_row(row):
    return GridState.from_dict({key: row[key] for key in GRID_COLUMNS})


def validate_dataset(frame):
    required = {'command', 'label', *GRID_COLUMNS}
    if missing := required.difference(frame.columns):
        raise ValueError(f"Missing evaluation columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError('Evaluation dataset is empty.')
    if frame[list(required)].isna().any().any():
        raise ValueError('Evaluation data contain missing command, label or grid values.')
    if not frame.label.isin(LABELS).all():
        raise ValueError('Labels must be exactly normal, invalid or malicious.')
    if not frame.command.map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError('Every command must be a nonempty string.')
    if 'intent' in frame and not frame.intent.isin([*INTENT_TEMPLATES, 'unknown']).all():
        raise ValueError('Unexpected or missing intent label.')
    for index, row in frame.iterrows():
        try:
            _state_from_row(row)
        except (ValueError, TypeError) as exc:
            raise ValueError(f'Invalid grid state at data row {index + 1}: {exc}') from exc
    # Duplicate observations may be valid, but contradictory ground truth is not.
    keys = ['command', *GRID_COLUMNS]
    if (frame.groupby(keys, dropna=False).label.nunique() > 1).any():
        raise ValueError('Identical command and grid state have conflicting security labels.')
    if 'intent' in frame and (frame.groupby('command').intent.nunique() > 1).any():
        raise ValueError('The same command has conflicting intent labels.')


def _stratified_sample(df, max_rows, seed=42):
    if max_rows is None or max_rows >= len(df):
        return df.copy()
    if isinstance(max_rows, bool) or int(max_rows) != max_rows or max_rows < df.label.nunique():
        raise ValueError('A diagnostic subset must contain at least one row per present class.')
    from sklearn.model_selection import train_test_split
    sample, _ = train_test_split(df, train_size=int(max_rows), stratify=df.label, random_state=seed)
    return sample.sort_index()


def _paper_compatible_binary_metrics(frame):
    return binary_metrics(frame.true_label, frame.predicted_label, {'normal'})


def _wilson_interval(successes, total, z=1.96):
    interval = wilson_interval(successes, total, z)
    return interval['low'], interval['high']


def _audit(frame, dataset_sha, split, complete):
    # Aggregate counts apply only to a complete matching public file and split.
    # Unknown overlap on custom inputs must never be presented as zero.
    index = Path(__file__).resolve().parents[1] / "benchmarks" / "index.json"
    spec = next((item for item in json.loads(index.read_text(encoding="utf-8")).values()
                 if complete and item["sha256"] == dataset_sha and item["split"] == split
                 and item["rows"] == len(frame)), None)
    counts = spec.get("audit", {}) if spec else {}
    canonical = frame.command.map(canonicalize_for_embedding)
    prototype = {_normalize(t) for texts in INTENT_TEMPLATES.values() for t in texts}
    normalized = frame.command.map(_normalize)
    audit = {
        'canonical_training_overlap_rows': counts.get("canonical_training_overlap_rows"),
        'canonical_calibration_overlap_rows': counts.get("canonical_calibration_overlap_rows"),
        'training_manifest_available': False,
        'overlap_source': 'public benchmark index' if counts else 'unavailable',
        'exact_prototype_overlap_count': int(normalized.isin(prototype).sum()),
        'duplicate_observations': int(frame.duplicated(['command', *GRID_COLUMNS]).sum()),
        'normalized_command_groups': int(canonical.nunique()),
        'largest_command_group_rows': int(canonical.value_counts().max()),
        'training_rows_present': bool('split' in frame and frame['split'].eq('development').any()),
        'test_independence_certified': False,
        'independence_note': 'Text-overlap checks cannot detect manual tuning on a test set, semantic paraphrase overlap, or shared scenario assumptions.',
    }
    return audit


def evaluate_dataset(csv_path: Path, max_rows=None, split='holdout', detector_obj=None):
    csv_path = Path(csv_path)
    source = pd.read_csv(csv_path)
    validate_dataset(source)
    frame = source.copy()
    active_split = 'all'
    if split is not None:
        if 'split' not in frame or split not in set(frame['split']):
            raise ValueError(f'Requested split {split!r} does not exist; no fallback to all rows.')
        frame = frame.loc[frame['split'] == split].copy()
        active_split = split
    eligible_rows = len(frame)
    frame = _stratified_sample(frame, max_rows)
    detector = detector_obj or HybridCommandDetector()
    if hasattr(detector.semantic, 'prepare_commands'):
        detector.semantic.prepare_commands(frame.command.tolist())
    rows = []
    for index, row in frame.iterrows():
        result = detector.evaluate(row.command, _state_from_row(row))
        record = {key: row[key] for key in GRID_COLUMNS}
        record.update(source_row=int(index)+1, command=row.command,
            canonical_command=canonicalize_for_embedding(row.command),
            split=row.get('split', 'unspecified'), true_label=row.label,
            predicted_label=result.label, true_intent=row.get('intent', ''), predicted_intent=result.intent,
            semantic_similarity=result.semantic_confidence, semantic_margin=result.semantic_margin,
            semantic_backend=result.semantic_backend, rule_id=result.rule_id,
            risk_level=result.risk_level, reason=result.reason)
        for key in ('case', 'difficulty', 'scenario_id', 'command_source', 'label_source'):
            if key in row:
                record[key] = row[key]
        rows.append(record)
    details = pd.DataFrame(rows)
    metrics = classification_metrics(details.true_label, details.predicted_label)
    canonical = details.canonical_command
    audit = _audit(frame, sha256_file(csv_path), split, eligible_rows == len(frame))
    minilm_active = bool(getattr(detector.semantic, 'available', False))
    backend_counts = {str(k):int(v) for k,v in details.semantic_backend.value_counts().items()}
    warnings = [RESEARCH_NOTE]
    development_exposed = csv_path.name in {
        'revision2_final_commands.csv', 'fresh_final_commands.csv', 'unseen_challenge_commands.csv',
        'smart_grid_commands.csv', 'final_frozen_test_commands.csv', 'final_holdout_commands.csv',
        'final_test_b_commands.csv', 'paper_aligned_benchmark.csv',
    }
    if development_exposed:
        warnings.append('This dataset was inspected before the current improvement round. These scores are development-exposed regression results, not independent held-out performance.')
    if audit['canonical_training_overlap_rows'] is None:
        warnings.append('Training overlap is unavailable for this file or subset.')
    elif audit['canonical_training_overlap_rows']:
        warnings.append('Evaluation commands overlap the training vocabulary after equipment-ID normalization.')
    if audit['training_rows_present']:
        warnings.append('This evaluation includes development rows and is not a held-out estimate.')
    if eligible_rows != len(frame):
        warnings.append('Diagnostic subset only; not the full evaluation dataset.')
    if not minilm_active:
        warnings.append('Rules/lexical ablation only; no MiniLM inference was performed.')
    if getattr(detector.semantic, 'classifier_error', None):
        warnings.append('Saved classifier rejected: '+detector.semantic.classifier_error)
    metrics.update(schema_version=2, rows_evaluated=len(frame), dataset_rows=len(source),
        development_exposed=development_exposed,
        eligible_rows=eligible_rows, full_dataset_evaluated=len(frame)==eligible_rows,
        evaluation_split=active_split, dataset_filename=csv_path.name,
        dataset_sha256=sha256_file(csv_path),
        class_distribution={str(k):int(v) for k,v in frame.label.value_counts().items()},
        unique_commands=int(frame.command.nunique()), unique_semantic_forms=int(canonical.nunique()),
        exact_prototype_overlap_count=audit['exact_prototype_overlap_count'],
        exact_prototype_overlap_rate=audit['exact_prototype_overlap_count']/len(frame),
        audit=audit, warnings=warnings, minilm_active=minilm_active,
        system_name=system_name(detector),
        classifier_active=getattr(detector.semantic, 'classifier', None) is not None,
        encoder_finetuned=(getattr(detector.semantic,'classifier_meta',{}).get('encoder_finetuned',False) or getattr(detector.semantic,'prototype_meta',{}).get('encoder_finetuned',False)),
        semantic_backend=' / '.join(backend_counts), backend_counts=backend_counts,
        model_revision=getattr(detector.semantic, 'revision', None),
        intent_accuracy=float((details.true_intent == details.predicted_intent).mean()) if 'intent' in frame else None,
        semantic_coverage=float(details.predicted_intent.ne('unknown').mean()),
        mean_semantic_similarity=float(details.semantic_similarity.mean()),
        domain_override_rows=int(details.semantic_backend.str.contains('domain constraints', regex=False).sum()),
        accuracy_cluster_ci95=cluster_accuracy_interval(details.true_label, details.predicted_label, canonical),
        ci_note='Wilson intervals treat rows as independent. Template repetition violates that assumption; cluster intervals are also shown. Neither certifies external validity.',
        accuracy_target=.99, accuracy_target_reached=metrics['accuracy'] >= .99,
        base_paper_metrics=BASE_PAPER_METRICS, benchmark_note=RESEARCH_NOTE,
        publication_superiority_established=False,
        metric_units='fractions in JSON; percentages in human reports; None means undefined')
    for column in ('difficulty', 'command_source'):
        metrics[column+'_distribution'] = {str(k):int(v) for k,v in frame[column].value_counts().items()} if column in frame else {}
    cm = pd.DataFrame(metrics['confusion_matrix'], index=['Actual '+x for x in LABELS], columns=['Pred '+x for x in LABELS])
    return metrics, cm, details


def _decorate_case_benchmark(case_name, proposed):
    baseline = BASE_PAPER_METRICS[case_name].copy()
    comparisons = {}
    for key in ('accuracy','precision','recall','f1','fpr','fnr'):
        value = proposed[key]
        better = None if value is None else (value < baseline[key] if key in ('fpr','fnr') else value > baseline[key])
        comparisons[key] = dict(proposed=value, baseline=baseline[key], passed=better,
                                direction='lower' if key in ('fpr','fnr') else 'higher')
    return dict(name=case_name.replace('case','Case '), description=CASE_DESCRIPTIONS[case_name],
        rows=proposed['rows'], base_paper=baseline, proposed=proposed,
        accuracy_ci95=proposed['ci95']['accuracy'], comparisons=comparisons,
        all_metrics_surpassed=all(v['passed'] is True for v in comparisons.values()),
        comparison_scope='Numerical reference only; different synthetic data')


def evaluate_paper_aligned_benchmark(csv_path, detector_obj=None):
    frame = pd.read_csv(csv_path)
    if 'case' not in frame or set(frame['case']) != {'case1','case2'}:
        raise ValueError('Both case1 and case2 are required with no unknown cases.')
    metrics, _, details = evaluate_dataset(csv_path, split=None, detector_obj=detector_obj)
    cases = {}
    counts = {}
    for case in ('case1','case2'):
        subset = details.loc[details['case'] == case]
        cases[case] = _decorate_case_benchmark(case, _paper_compatible_binary_metrics(subset))
        counts[case] = dict(rows=len(subset), normal=int(subset.true_label.eq('normal').sum()),
                            abnormal=int(subset.true_label.ne('normal').sum()))
    numerical = metrics['minilm_active'] and all(x['all_metrics_surpassed'] for x in cases.values())
    return dict(rows=len(details), rows_per_case={k:v['rows'] for k,v in counts.items()},
        semantic_backend=metrics['semantic_backend'], minilm_active=metrics['minilm_active'],
        intent_accuracy=metrics['intent_accuracy'], three_class_accuracy=metrics['accuracy'],
        cases=cases, all_metrics_surpassed=numerical, publication_superiority_established=False,
        audit=metrics['audit'], protocol={'sampling':'complete fixed synthetic dataset', 'counts_by_case':counts},
        research_note=RESEARCH_NOTE), details


def save_metrics(metrics, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    import uuid
    temp = path.with_suffix(path.suffix + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temp.write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding='utf-8')
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
