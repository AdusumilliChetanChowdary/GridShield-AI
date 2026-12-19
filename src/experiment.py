"""Run snapshots, immutable output directories and prediction-based verification."""
from __future__ import annotations
import copy
import importlib.metadata
import json
import platform
import uuid
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from .config import ROOT_DIR, REPORT_DIR, MODEL_DIR
from .detector import HybridCommandDetector
from .evaluation import evaluate_dataset, evaluate_paper_aligned_benchmark, save_metrics, sha256_file
from .metrics import classification_metrics
from .model_runtime import load_trained_hybrid, require_trained_hybrid

SUMMARY_KEYS = ('accuracy', 'precision_macro', 'recall_macro', 'f1_macro',
                'fpr_macro', 'fnr_macro', 'intent_accuracy', 'error_count')


def paired_comparison(hybrid, rules):
    keys = ['source_row','command','true_label']
    joined = hybrid.merge(rules,on=keys,suffixes=('_hybrid','_rules'),validate='one_to_one')
    if len(joined) != len(hybrid) or len(joined) != len(rules):
        raise ValueError('Paired systems did not evaluate the identical observations.')
    h = joined.predicted_label_hybrid == joined.true_label
    r = joined.predicted_label_rules == joined.true_label
    label_diff = joined.predicted_label_hybrid != joined.predicted_label_rules
    intent_diff = joined.predicted_intent_hybrid != joined.predicted_intent_rules
    return dict(rows=len(joined),hybrid_only_correct=int((h & ~r).sum()),
        rules_only_correct=int((r & ~h).sum()),both_correct=int((h & r).sum()),
        both_wrong=int((~h & ~r).sum()),label_disagreements=int(label_diff.sum()),
        intent_disagreements=int(intent_diff.sum()),
        disagreement_command_forms=int(joined.loc[label_diff,'canonical_command_hybrid'].nunique()),
        note='Same-row comparison. Repeated command forms are not independent evidence of a population accuracy gain.'), joined.loc[label_diff | intent_diff]


def comparison_modes(model, comparison_detector=None):
    """Include real MiniLM and rules whenever comparison is requested."""
    if model.semantic.available:
        hybrid = require_trained_hybrid(model)
        modes = [('rules_only', HybridCommandDetector(backend='lexical'))]
    else:
        hybrid = require_trained_hybrid(comparison_detector) if comparison_detector is not None else load_trained_hybrid()
        modes = [('minilm_hybrid', hybrid)]
    semantic = copy.copy(hybrid.semantic)
    semantic.use_domain_constraints = False
    modes.append(('minilm_without_domain_constraints', HybridCommandDetector(semantic=semantic)))
    prototypes = copy.copy(semantic)
    prototypes.classifier = None
    modes.append(('minilm_prototypes_without_domain_constraints', HybridCommandDetector(semantic=prototypes)))
    return modes


def snapshot(dataset):
    code_paths = sorted({ROOT_DIR/'app.py', *ROOT_DIR.glob('src/*.py'), *ROOT_DIR.glob('scripts/*.py'), *ROOT_DIR.glob('hosted/*.py')})
    model_paths = sorted(p for p in MODEL_DIR.rglob('*') if p.is_file() and p.suffix in {'.npz','.json','.safetensors','.txt'})
    versions = {}
    for name in ('numpy','pandas','scipy','scikit-learn','sentence-transformers','torch','transformers','Flask','pandapower'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {'dataset_sha256':sha256_file(dataset), 'dataset_filename':Path(dataset).name,
            'source_sha256':{p.relative_to(ROOT_DIR).as_posix():sha256_file(p) for p in code_paths},
            'model_sha256':{p.relative_to(ROOT_DIR).as_posix():sha256_file(p) for p in model_paths},
            'python':platform.python_version(), 'dependencies':versions}


def verify_frozen_protocol(path, current):
    frozen = json.loads(Path(path).read_text())
    if frozen['snapshot'] != current:
        raise ValueError('Frozen protocol differs from current data, source, models or dependencies. Do not reuse it for a changed experiment.')
    return frozen


def run_evaluation(dataset, split=None, detector=None, paper_path=None, ablations=False, protocol_path=None, output_root=REPORT_DIR, comparison_detector=None):
    dataset = Path(dataset)
    model = detector or load_trained_hybrid()
    before = snapshot(dataset)
    frozen = verify_frozen_protocol(protocol_path, before) if protocol_path else None
    if frozen and split is not None:
        raise ValueError('A frozen evaluation must use the whole specified CSV.')
    modes = comparison_modes(model, comparison_detector) if ablations else []
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'-'+uuid.uuid4().hex[:8]
    metrics, cm, details = evaluate_dataset(dataset, split=split, detector_obj=model)
    if frozen and (metrics['audit']['canonical_training_overlap_rows'] is None or
                   metrics['audit']['canonical_calibration_overlap_rows'] is None):
        raise ValueError('Cannot certify overlap for an unknown dataset with the public release.')
    if frozen and (metrics['audit']['canonical_training_overlap_rows'] or metrics['audit']['canonical_calibration_overlap_rows'] or metrics['audit']['training_rows_present']):
        raise ValueError('Frozen evaluation has training overlap or contains development rows.')
    paper_details = None
    if paper_path is not None:
        paper, paper_details = evaluate_paper_aligned_benchmark(paper_path, detector_obj=model)
        metrics.update(paper_compatible_benchmarks=paper['cases'], paper_benchmark_passed=paper['all_metrics_surpassed'], paper_benchmark=paper)
    ablation_results = {}
    for name, det in modes:
        ablation_results[name] = evaluate_dataset(dataset, split=split, detector_obj=det)
    after = snapshot(dataset)
    if before != after:
        raise RuntimeError('Inputs changed during evaluation; no report will be promoted.')
    run_dir = Path(output_root)/'runs'/run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    metrics.update(run_id=run_id, generated_at_utc=datetime.now(timezone.utc).isoformat(),
                   evaluation_dataset_label=dataset.name, evaluation_source=dataset.name,
                   frozen_protocol_id=frozen['protocol_id'] if frozen else None,
                   frozen_protocol_verified=bool(frozen))
    if frozen:
        metrics['warnings'].append('A matching frozen snapshot proves reproducibility of these files, not independence of test design.')
    if ablation_results:
        metrics['ablations'] = {name:{key:result[0][key] for key in
            (*SUMMARY_KEYS, 'system_name', 'minilm_active', 'classifier_active')}
            for name,result in ablation_results.items()}
        hybrid_predictions = details if model.semantic.available else ablation_results['minilm_hybrid'][2]
        rule_predictions = ablation_results['rules_only'][2] if model.semantic.available else details
        paired, disagreements = paired_comparison(hybrid_predictions,rule_predictions)
        metrics['hybrid_rules_comparison'] = paired
        disagreements.to_csv(run_dir/'hybrid_rules_disagreements.csv',index=False)
    details.to_csv(run_dir/'predictions.csv', index=False)
    cm.to_csv(run_dir/'confusion_matrix.csv')
    if paper_details is not None:
        paper_details.to_csv(run_dir/'paper_predictions.csv', index=False)
    for name,(m, matrix, predictions) in ablation_results.items():
        save_metrics(m, run_dir/(name+'.json'))
        predictions.to_csv(run_dir/(name+'_predictions.csv'), index=False)
    metrics['files'] = {p.stem: sha256_file(p) for p in sorted(run_dir.glob('*.csv'))}
    save_metrics(metrics, run_dir/'metrics.json')
    from .reporting import build_text_report
    (run_dir/'report.txt').write_text(build_text_report({}, metrics), encoding='utf-8')
    save_metrics({'schema_version':2, 'run_id':run_id, 'snapshot':before,
                  'frozen_protocol':frozen,
                  'artifacts':{p.name:sha256_file(p) for p in sorted(run_dir.iterdir()) if p.is_file()}}, run_dir/'manifest.json')
    verify_run(run_dir)
    # Only verified runs can become the default displayed result.
    save_metrics(metrics, Path(output_root)/'last_evaluation.json')
    save_metrics({'run_id':run_id, 'relative_run_path':run_dir.relative_to(output_root).as_posix()}, Path(output_root)/'latest_run.json')
    return metrics, cm, details, run_dir


def _assert_metrics_match(saved, predictions):
    computed = classification_metrics(predictions.true_label, predictions.predicted_label)
    for key, value in computed.items():
        if saved.get(key) != value:
            raise ValueError(f'Metric {key} does not match saved predictions.')
    if saved.get('intent_accuracy') is not None:
        accuracy = float((predictions.true_intent == predictions.predicted_intent).mean())
        if accuracy != saved['intent_accuracy']:
            raise ValueError('Intent accuracy differs from saved predictions.')
    if saved['rows_evaluated'] != len(predictions):
        raise ValueError('Prediction row count does not match metrics.')


def latest_directory(root=REPORT_DIR):
    """Resolve by run ID, including reports copied from a Windows installation."""
    import re
    root = Path(root)
    metadata = json.loads((root/'latest_run.json').read_text(encoding='utf-8'))
    run_id = metadata['run_id']
    if not isinstance(run_id, str) or not re.fullmatch(r'[0-9]{8}T[0-9]+Z-[0-9a-f]{8}', run_id):
        raise ValueError('Invalid latest report ID.')
    directory = root / 'runs' / run_id
    if not directory.resolve().is_relative_to(root.resolve()) or directory.is_symlink():
        raise ValueError('Report directory is outside the reports folder.')
    return directory


def verify_run(run_dir):
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir/'manifest.json').read_text())
    required = {'metrics.json', 'predictions.csv', 'confusion_matrix.csv'}
    if not required.issubset(manifest['artifacts']):
        raise ValueError('Manifest is missing required prediction artifacts.')
    for name, expected in manifest['artifacts'].items():
        if Path(name).name != name or '\\' in name or (run_dir/name).is_symlink() or sha256_file(run_dir/name) != expected:
            raise ValueError(f'Artifact hash mismatch: {name}')
    metrics = json.loads((run_dir/'metrics.json').read_text())
    if manifest.get('run_id') != metrics.get('run_id'):
        raise ValueError('Manifest and metrics identify different runs.')
    predictions = pd.read_csv(run_dir/'predictions.csv')
    _assert_metrics_match(metrics, predictions)
    matrix = pd.read_csv(run_dir/'confusion_matrix.csv', index_col=0).values.tolist()
    if matrix != metrics['confusion_matrix']:
        raise ValueError('Confusion matrix CSV does not match predictions.')
    for name in metrics.get('ablations', {}):
        if name not in {'minilm_hybrid', 'rules_only', 'minilm_without_domain_constraints',
                        'minilm_prototypes_without_domain_constraints'}:
            raise ValueError('Unknown comparison method.')
        if not {name+'.json', name+'_predictions.csv'}.issubset(manifest['artifacts']):
            raise ValueError('Comparison artifacts are missing from manifest.')
        saved = json.loads((run_dir/(name+'.json')).read_text())
        other = pd.read_csv(run_dir/(name+'_predictions.csv'))
        shared = ['source_row', 'command', 'true_label', 'true_intent', 'canonical_command']
        shared += [k for k in ('pv_output_kw', 'load_demand_kw', 'battery_soc_pct', 'minimum_soc_pct',
                   'maximum_soc_pct', 'transformer_status', 'storage_status', 'electricity_price',
                   'fault_present', 'breaker_tripped', 'protection_action', 'switch_status') if k in predictions]
        if not predictions[shared].equals(other[shared]):
            raise ValueError('Comparison rows or reference values differ from the primary run.')
        _assert_metrics_match(saved, other)
        for key in SUMMARY_KEYS:
            if metrics['ablations'][name][key] != saved[key]:
                raise ValueError(f'Comparison summary {name}.{key} does not match its verified result.')
        if saved['dataset_sha256'] != metrics['dataset_sha256'] or saved['evaluation_split'] != metrics['evaluation_split']:
            raise ValueError('Comparison systems did not evaluate the same dataset and split.')
    if 'hybrid_rules_comparison' in metrics:
        hybrid = predictions if metrics['minilm_active'] else pd.read_csv(run_dir/'minilm_hybrid_predictions.csv')
        rules = pd.read_csv(run_dir/'rules_only_predictions.csv') if metrics['minilm_active'] else predictions
        actual, disagreements = paired_comparison(hybrid,rules)
        if actual != metrics['hybrid_rules_comparison']:
            raise ValueError('Paired Hybrid/Rules summary does not match predictions.')
        saved_disagreements = pd.read_csv(run_dir/'hybrid_rules_disagreements.csv')
        if len(saved_disagreements) != len(disagreements) or (len(disagreements) and not saved_disagreements.equals(disagreements.reset_index(drop=True))):
            raise ValueError('Paired disagreement details mismatch.')
    if 'paper_compatible_benchmarks' in metrics:
        from .evaluation import _paper_compatible_binary_metrics
        paper = pd.read_csv(run_dir/'paper_predictions.csv')
        for case, result in metrics['paper_compatible_benchmarks'].items():
            if _paper_compatible_binary_metrics(paper.loc[paper['case'] == case]) != result['proposed']:
                raise ValueError('Case metrics do not match paper benchmark predictions.')
    return {'verified':True, 'run_id':metrics['run_id'], 'rows':len(predictions),
            'note':'Checksums and arithmetic verified. This is not a certification of labels, model validity, or publication claims.'}


def read_saved_metrics(directory):
    """Check the summary against its run manifest before displaying it.

    For classification arithmetic and the remaining files use verify_run().
    """
    from hashlib import sha256
    root = Path(directory)
    manifest_path, summary_path = root / "manifest.json", root / "metrics.json"
    if manifest_path.is_symlink() or summary_path.is_symlink():
        raise ValueError("Expected local report files.")
    manifest = json.loads(manifest_path.read_bytes())
    raw = summary_path.read_bytes()
    if manifest["run_id"] != root.name or sha256(raw).hexdigest() != manifest["artifacts"]["metrics.json"]:
        raise ValueError("Run summary does not match the stored manifest.")
    metrics = json.loads(raw)
    if metrics["run_id"] != root.name or metrics["schema_version"] != 2:
        raise ValueError("Unsupported or mismatched run summary.")
    return metrics
