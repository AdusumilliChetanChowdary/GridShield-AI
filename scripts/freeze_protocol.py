from pathlib import Path
import argparse
import uuid
import sys
from datetime import datetime, timezone
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiment import snapshot
from src.evaluation import save_metrics

if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Snapshot a model and complete test CSV before evaluation. Does not certify unseen data.')
    p.add_argument('--dataset', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    if a.output.exists():
        p.exit(1, 'Protocol already exists. Preserve it and choose a new filename for a new experiment.\n')
    save_metrics({'protocol_id':uuid.uuid4().hex, 'created_at_utc':datetime.now(timezone.utc).isoformat(),
                  'snapshot':snapshot(a.dataset),
                  'scope':'Reproducibility snapshot only; independently collect/review test data before claiming generalization.'}, a.output)
    print('Saved protocol:', a.output)
