"""Run the registered-user simulator on loopback. No Render credentials needed."""
import argparse
import os
from pathlib import Path
import re
import sys
import threading
import webbrowser

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5000, help="Loopback port (default 5000)")
    parser.add_argument("--open", action="store_true", help="Open the local page in a browser")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="Discard demo accounts at shutdown")
    mode.add_argument("--profile", help="Use an independent local account store")
    args = parser.parse_args(argv)
    if os.environ.get("RENDER") == "true":
        parser.error("On Render, run python -m hosted.site.")
    if not 1024 <= args.port <= 65535:
        parser.error("Choose a port from 1024 to 65535.")
    if args.profile is not None and not re.fullmatch(r"[a-zA-Z0-9_-]{1,40}", args.profile):
        parser.error("Use 1–40 letters, numbers, underscores or hyphens in the profile name.")
    if sys.version_info[:2] != (3, 12):
        print("GridShield was tested with Python 3.12.", file=sys.stderr)
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"
    try:
        from waitress import create_server
        from hosted.site import create_preview
        from restore_weights import restore
        restore()
        store = ROOT / "private" / ("profile-" + args.profile if args.profile else "accounts")
        app = create_preview(local_port=args.port, account_directory=None if args.demo else store)
    except ModuleNotFoundError as exc:
        parser.exit(1, f"Missing package {exc.name}. Run setup_windows.bat or sh setup.sh first.\n")
    url = f"http://127.0.0.1:{args.port}/"
    server = None
    try:
        server = create_server(app, host="127.0.0.1", port=args.port, threads=2, url_scheme="http",
                               clear_untrusted_proxy_headers=True, expose_tracebacks=False,
                               max_request_body_size=65536, max_request_header_size=16384)
        print(f"Open {url}   Press Ctrl+C to stop.", flush=True)
        if args.open:
            threading.Timer(0.25, webbrowser.open, args=(url,)).start()
        server.run()
    except KeyboardInterrupt:
        pass
    finally:
        if server is not None:
            server.close()
        app.extensions["workdir"].cleanup()


if __name__ == "__main__":
    main()
