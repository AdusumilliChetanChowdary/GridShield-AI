"""Restore the published MiniLM encoder from its 29 versioned parts."""
import hashlib
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "models" / "minilm" / "model.safetensors"
EXPECTED = "f2b896b54f29f3b576efdb742b80fe39631722a48a3dfefe656e3eab9fedeff5"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def restore():
    if WEIGHTS.exists():
        if digest(WEIGHTS) != EXPECTED:
            raise SystemExit("Unexpected encoder. Back it up and move it out of models/minilm before restoring.")
        return WEIGHTS
    # Do not expose partial weights if setup is interrupted.
    with tempfile.NamedTemporaryFile(dir=WEIGHTS.parent, suffix=".partial", delete=False) as stage:
        partial = Path(stage.name)
    try:
        with partial.open("wb") as output:
            for n in range(29):
                piece = ROOT / "weights" / f"encoder.{n:02d}"
                if not piece.is_file():
                    raise SystemExit(f"Missing {piece.name}. Download the complete repository.")
                output.write(piece.read_bytes())
        if digest(partial) != EXPECTED:
            raise SystemExit("Encoder checksum mismatch. Check the files under weights.")
        os.replace(partial, WEIGHTS)
    finally:
        partial.unlink(missing_ok=True)
    return WEIGHTS


if __name__ == "__main__":
    restore()
    print("Verified the original MiniLM weights.")
