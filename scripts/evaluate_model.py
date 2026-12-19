from pathlib import Path
import argparse
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import FINAL_HOLDOUT_PATH, PAPER_BENCHMARK_PATH
from src.detector import HybridCommandDetector
from src.experiment import run_evaluation
from src.metrics import percentage
from src.model_runtime import load_trained_hybrid


def main():
    p = argparse.ArgumentParser(description='Complete measured evaluation; MiniLM required unless rules-only is explicitly selected.')
    p.add_argument('--dataset', type=Path, default=ROOT/"data/revision2_final_commands.csv")
    p.add_argument('--split', default=None)
    p.add_argument('--backend', choices=['minilm','lexical'], default='minilm')
    p.add_argument('--paper-reference', action='store_true')
    p.add_argument('--ablations', action='store_true', help='Compare MiniLM and rules on the same data; requires MiniLM even with --backend lexical.')
    p.add_argument('--frozen-protocol', type=Path)
    args = p.parse_args()
    try:
        metrics, _, _, directory = run_evaluation(args.dataset, args.split,
            load_trained_hybrid() if args.backend == 'minilm' else HybridCommandDetector(backend='lexical'),
            PAPER_BENCHMARK_PATH if args.paper_reference else None,
            args.ablations, args.frozen_protocol)
    except (ValueError, RuntimeError, OSError) as exc:
        p.exit(1, f'Evaluation stopped: {exc}\n')
    print('System:', metrics['system_name'])
    for label, key in [('Accuracy','accuracy'),('Precision (macro)','precision_macro'),('Recall (macro)','recall_macro'),('F1 (macro)','f1_macro'),('FPR (macro)','fpr_macro'),('FNR (macro)','fnr_macro')]:
        print(f'{label:20s} {percentage(metrics[key])}')
    print(f'Actual errors: {metrics["error_count"]}/{metrics["rows_evaluated"]}')
    print('Report:',directory)
    print('Synthetic project evaluation; superiority over the paper has not been established.')

if __name__ == '__main__':
    main()
