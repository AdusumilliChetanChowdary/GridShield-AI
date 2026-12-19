"""Input validation for optional offline training. No training samples are bundled."""
from functools import lru_cache
import hashlib
import pandas as pd
from .config import ROOT_DIR
from .minilm_service import INTENT_TEMPLATES, canonicalize_for_embedding


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def _read():
    path = ROOT_DIR / "private" / "training.csv"
    if not path.is_file():
        raise FileNotFoundError("Supply your own private/training.csv. See TRAINING.md for the schema.")
    frame = pd.read_csv(path)
    columns = {"command", "intent", "family", "split"}
    if not columns.issubset(frame.columns) or frame[list(columns)].isna().any().any():
        raise ValueError("Training requires complete command, intent, family and split fields.")
    if set(frame.split) != {"training", "calibration"}:
        raise ValueError("Use disjoint training and calibration splits.")
    if not set(frame.intent).issubset({*INTENT_TEMPLATES, "unknown"}):
        raise ValueError("Unsupported intent in training data.")
    frame["canonical_command"] = frame.command.map(canonicalize_for_embedding)
    if frame.canonical_command.duplicated().any() or frame.canonical_command.eq("").any():
        raise ValueError("Use unique, nonempty command forms across both splits.")
    return frame


def load_upgrade_split(split):
    frame = _read()
    return frame.loc[frame.split.eq(split)].sort_values("canonical_command").reset_index(drop=True)


def load_training_rows():
    return load_upgrade_split("training")
