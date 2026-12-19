"""Start a named local store while keeping each person's login separate."""
from run_local import main

if __name__ == "__main__":
    name = input("Profile name (letters, digits, dash or underscore): ").strip()
    raise SystemExit(main(["--profile", name, "--open"]))
