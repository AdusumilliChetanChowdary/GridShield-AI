"""Verify the full runtime, including real inference, feeder calculation and UI."""
import os
from pathlib import Path
import sys


def check():
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    from restore_weights import restore
    from hosted.site import create_preview
    from hosted.benchmark import SOURCES, read_frame
    restore()
    app = create_preview(local_port=5000)
    try:
        for name in (*SOURCES, "paper"):
            read_frame(name)
        result = app.test_client().get("/", base_url="http://127.0.0.1:5000")
        if result.status_code != 200 or "Battery charging" not in result.text:
            raise RuntimeError("Homepage check failed")
        print(f"Passed MiniLM, AC simulation, homepage and {len(SOURCES)} dataset selections.")
        print("Model directory", Path(__file__).parent / "models")
    finally:
        app.extensions["workdir"].cleanup()


if __name__ == "__main__":
    try:
        check()
    except (ImportError, RuntimeError, ValueError, OSError) as error:
        sys.exit(f"Setup check failed. {error}")
