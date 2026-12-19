"""Regenerate development fixtures only with an explicit opt-in.

Supplied evaluation CSVs are retained unchanged. To replace them deliberately,
use --force and treat the new datasets as a new, documented experiment.
"""
from pathlib import Path
import argparse
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.config import DATASET_PATH, CHALLENGE_DATASET_PATH, ERROR_ANALYSIS_HOLDOUT_PATH, FINAL_HOLDOUT_PATH, PAPER_BENCHMARK_PATH
from src.data_generator import generate_balanced_dataset
from src.challenge_generator import generate_unseen_challenge_dataset
from src.final_holdout_generator import generate_final_holdout_dataset
from src.final_frozen_generator import generate_frozen_final_dataset
from src.paper_benchmark_generator import generate_paper_aligned_benchmark

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--force',action='store_true',help='Explicitly overwrite existing synthetic fixtures')
    a=p.parse_args()
    jobs=[
        (DATASET_PATH,generate_balanced_dataset,dict(per_class=1200,seed=42,holdout_fraction=.25)),
        (CHALLENGE_DATASET_PATH,generate_unseen_challenge_dataset,dict(per_class=400,seed=314159)),
        (ERROR_ANALYSIS_HOLDOUT_PATH,generate_final_holdout_dataset,dict(per_class=400,seed=271828)),
        (FINAL_HOLDOUT_PATH,generate_frozen_final_dataset,dict(per_class=400,seed=141421)),
        (PAPER_BENCHMARK_PATH,generate_paper_aligned_benchmark,dict(normal_per_case=1320,abnormal_per_case=620,seed=2025)),
    ]
    for path,generator,kwargs in jobs:
        if path.exists() and not a.force:
            print('Preserved existing:',path.name)
            continue
        frame=generator(path,**kwargs)
        print('Generated synthetic fixture:',path.name,len(frame),'rows')
