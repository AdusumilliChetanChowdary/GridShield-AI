# Optional offline training

The simulator runs directly from the published model. Its original training corpus, language banks and calibration rows are private. The public synthetic benchmarks are for evaluation. Keep them separate from model fitting.

To experiment with your own data, create a local `private/training.csv` in UTF-8. The reader checks the following columns.

| Column | Meaning |
| --- | --- |
| `command` | A fictional command with a unique normalized form across both splits |
| `intent` | One of `start_charge`, `start_discharge`, `shutdown_storage`, `start_storage`, `open_switch`, `close_switch`, `trip_breaker`, `reset_breaker` or `unknown` |
| `family` | A group identifier shared by related phrasings |
| `split` | Either `training` or `calibration` |

Use both splits, with every class represented. Use at least five distinct training families per class for grouped cross-validation. Keep related families together. Install `requirements-dev.txt` for the classifier and prototype experiments, then run the following commands in that environment.

```sh
python scripts/train_intent_classifier.py
python scripts/train_prototype_model.py
```

The scripts write experiment files under `private/trained/`. They do not switch the simulator to a different model. The simulator continues to verify the published weights.

Encoder fine-tuning is optional. It requires the additional packages in `requirements-training.txt` and a local copy of the original base checkpoint. Supply your own directories to `python scripts/finetune_encoder.py --base-model PATH_TO_BASE_CHECKPOINT --output private/encoder-experiment`. Keep training data, checkpoints and reports out of Git. Different training data will produce different results.
