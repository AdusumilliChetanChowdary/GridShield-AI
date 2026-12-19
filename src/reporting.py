from datetime import datetime, timezone
import csv
from io import StringIO
from .metrics import percentage


def _spreadsheet_text(value):
    if isinstance(value, str) and value.lstrip().lstrip("\ufeff").lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def export_log_rows(rows):
    """Stream UTF-8 data in Excel-compatible batches, including the column header."""
    buffer = StringIO(newline="")
    writer = csv.writer(buffer)
    buffer.write("\ufeff")
    try:
        for row in rows:
            writer.writerow([_spreadsheet_text(value) for value in row])
            if buffer.tell() >= 65536:
                yield buffer.getvalue().encode("utf-8")
                buffer.seek(0)
                buffer.truncate(0)
        if buffer.tell():
            yield buffer.getvalue().encode("utf-8")
    finally:
        if hasattr(rows, "close"):
            rows.close()


def logs_to_csv_bytes(logs):
    """Compatibility wrapper for existing notebook callers."""
    return b"".join(export_log_rows(([list(logs[0])] + [row.values() for row in logs]) if logs else []))


_pct = percentage


def build_text_report(counts, metrics=None):
    lines = ['GRIDSHIELD AI EVALUATION REPORT',
             'Generated UTC: '+datetime.now(timezone.utc).isoformat(timespec='seconds')]
    if counts:
        lines.extend(["", "YOUR TEMPORARY ACTIVITY", f"Commands: {counts['total']}",
                      f"Normal: {counts['normal']}   Invalid: {counts['invalid']}   Malicious: {counts['malicious']}",
                      f"Open alerts: {counts['open_alerts']}"])
    if not metrics or metrics.get('schema_version') != 2:
        return '\n'.join(lines+['', 'No matching saved evaluation is available. Check the report files or run a new evaluation.'])
    lines += ["", "EXAMPLE RUN" if metrics.get("example") else "YOUR SAVED RUN",
        "Measured UTC: " + metrics["generated_at_utc"], "Split: " + metrics["evaluation_split"],
        'Dataset: '+metrics['dataset_filename'], 'Run: '+metrics.get('run_id','unsaved'),
        'System: '+metrics.get('system_name', 'MiniLM system' if metrics['minilm_active'] else 'Rules only (no MiniLM)'),
        'Backend: '+metrics['semantic_backend'], 'Rows: '+str(metrics['rows_evaluated']),
        'Dataset SHA256: '+metrics['dataset_sha256'],
        'Scope: synthetic project validation. Publication superiority is not established.',
        '', 'THREE CLASS METRICS', 'Precision, recall, F1, FPR and FNR are unweighted macro averages.']
    for title, key in [('Accuracy','accuracy'),('Intent','intent_accuracy'),('Precision','precision_macro'),('Recall','recall_macro'),('F1-Score','f1_macro'),('FPR','fpr_macro'),('FNR','fnr_macro')]:
        lines.append(f'{title:12s} {percentage(metrics[key])}')
    ci = metrics['accuracy_ci95']; cluster = metrics['accuracy_cluster_ci95']
    lines += [f'Errors: {metrics["error_count"]}/{metrics["rows_evaluated"]}',
        f'Accuracy 95% Wilson interval: {percentage(ci["low"])} to {percentage(ci["high"])}',
        f'Accuracy 95% command-cluster bootstrap: {percentage(cluster["low"])} to {percentage(cluster["high"])}',
        metrics['ci_note'], '', 'CONFUSION MATRIX', 'Rows actual; columns predicted: normal, invalid, malicious']
    for name,row in zip(metrics['confusion_matrix_labels'],metrics['confusion_matrix']):
        lines.append(f'{name:12s} {row}')
    for task, result in metrics['binary_tasks'].items():
        lines += ['', task.upper(), 'Positive: '+result['positive_class'], result['meaning'],
            f'TP={result["tp"]}, TN={result["tn"]}, FP={result["fp"]}, FN={result["fn"]}']
        for name in ('accuracy','precision','recall','f1','fpr','fnr'):
            lines.append(f'{name:12s} {percentage(result[name])}')
        for name in ('fpr','fnr'):
            interval = result['ci95'][name]
            numerator = result['fp' if name == 'fpr' else 'fn']
            denominator = result[name+'_denominator']
            lines.append(f'{name.upper()} count {numerator}/{denominator}; 95% Wilson {percentage(interval["low"])} to {percentage(interval["high"])}')
    lines += ['', 'PER CLASS METRICS']
    for name,m in metrics['per_class_metrics'].items():
        lines.append(name+': '+', '.join(k+'='+percentage(m[k]) for k in ('precision','recall','f1','fpr','fnr')))
    if metrics.get('ablations'):
        lines += ['', 'SAME DATA ABLATIONS']
        for name,m in metrics['ablations'].items():
            lines.append(m.get('system_name', name))
            lines.append(', '.join(k+'='+percentage(m[k]) for k in
                         ('accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 'fpr_macro', 'fnr_macro')))
            lines.append('Errors: '+str(m['error_count']))
    if metrics.get('hybrid_rules_comparison'):
        pair = metrics['hybrid_rules_comparison']
        lines += ['', 'PAIRED HYBRID / RULES COMPARISON',
            f'Hybrid only correct: {pair["hybrid_only_correct"]}; rules only correct: {pair["rules_only_correct"]}',
            f'Label disagreements: {pair["label_disagreements"]}; command forms: {pair["disagreement_command_forms"]}',
            pair['note']]
    for case, b in metrics.get('paper_compatible_benchmarks',{}).items():
        lines += ['', b['name']+' PUBLISHED REFERENCE COMPARISON', 'Normal is positive; different datasets; numerical comparison only.']
        for key in ('accuracy','precision','recall','f1','fpr','fnr'):
            lines.append(f'{key:12s} project {percentage(b["proposed"][key])} | paper {percentage(b["base_paper"][key])}')
        lines.append('Paper F1 is derived from rounded published precision and recall, not reported in Table 1.')
    audit=metrics['audit']
    lines += ['', 'EVALUATION AUDIT',
        f'Unique command strings: {metrics["unique_commands"]}; canonical forms: {metrics["unique_semantic_forms"]}',
        f'Canonical training overlap rows: {audit["canonical_training_overlap_rows"]}',
        f'Calibration overlap rows: {audit["canonical_calibration_overlap_rows"]}',
        f'Exact prototype overlap rows: {metrics["exact_prototype_overlap_count"]}',
        f'Domain override rows: {metrics["domain_override_rows"]}',
        f'Test independence certified: {audit["test_independence_certified"]}',
        audit['independence_note'], '', 'INTERPRETATION',
        '0.00% means no errors of that type observed in this finite sample; it does not prove a zero population error rate.',
        'All numbers are derived from predictions. No errors or successes are inserted to meet a target.',
        *metrics['warnings']]
    lines.extend(["", "CSV FILES (SHA-256)", *(f"{name}.csv  {digest}" for name, digest in metrics["files"].items())])
    return '\n'.join(lines)
