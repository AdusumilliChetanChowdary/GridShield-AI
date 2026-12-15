"""Reassemble the original model from the versioned parts and check its digest."""
from pathlib import Path
import os,hashlib
root=Path(__file__).resolve().parent
output=root/"models"/"minilm"/"model.safetensors"
expected="f2b896b54f29f3b576efdb742b80fe39631722a48a3dfefe656e3eab9fedeff5"

def matches(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()==expected

if not output.exists() or not matches(output):
    parts=root/"weights"
    staged=output.with_suffix(".partial")
    try:
        with staged.open("wb") as h:
            for n in range(29):
                h.write((parts/f"encoder.{n:02d}").read_bytes())
        if not matches(staged):
            raise SystemExit("Encoder checksum mismatch. Build stopped.")
        os.replace(staged,output)
    finally:
        staged.unlink(missing_ok=True)
print("Verified the original MiniLM weights.")
