from pathlib import Path
import argparse
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiment import verify_run, latest_directory

if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Verify saved artifact hashes and recompute classification metrics from predictions.')
    p.add_argument('run_directory', type=Path, nargs='?')
    a = p.parse_args()
    try:
        path = a.run_directory or latest_directory()
        result = verify_run(path)
        if a.run_directory is None:
            if result['run_id'] != path.name:
                raise ValueError("Default report ID disagrees with the saved run.")
            if json.loads((ROOT/'reports/last_evaluation.json').read_bytes()) != json.loads((path/'metrics.json').read_bytes()):
                raise ValueError("Default metrics differ from the recorded run.")
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, KeyError) as exc:
        p.exit(1, f'Verification failed: {exc}\n')
