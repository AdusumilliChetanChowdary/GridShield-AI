"""Start a local demonstration with disposable accounts."""
from run_local import main

if __name__ == "__main__":
    raise SystemExit(main(["--demo", "--port", "5001", "--open"]))
