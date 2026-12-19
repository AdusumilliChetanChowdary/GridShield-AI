"""Expand the public benchmark CSVs for offline CLI use without replacing local changes."""
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def prepare():
    source, output = ROOT / "benchmarks", ROOT / "data"
    output.mkdir(exist_ok=True)
    catalog = json.loads((source / "index.json").read_text(encoding="utf-8"))
    checked = set()
    for spec in catalog.values():
        filename = spec["filename"]
        if Path(filename).name != filename or not filename.endswith(".csv"):
            raise ValueError("Invalid benchmark filename.")
        if filename in checked:
            continue
        data = gzip.decompress((source / (filename + ".gz")).read_bytes())
        if hashlib.sha256(data).hexdigest() != spec["sha256"]:
            raise ValueError(f"Checksum mismatch for {filename}")
        path = output / filename
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError(f"Move your edited copy of {filename} before restoring this benchmark.")
        else:
            path.write_bytes(data)
        checked.add(filename)
    return len(checked)


if __name__ == "__main__":
    print(f"Verified and prepared {prepare()} public CSV files.")
