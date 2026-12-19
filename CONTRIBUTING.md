# Contributing

Use a separate branch and follow the [participation guidelines](CODE_OF_CONDUCT.md) and [security policy](SECURITY.md).

1. Reproduce the issue with fictional commands and a disposable local account.
2. Add a test for the affected behaviour. For simulation changes, verify boundary values and confirm that rejected steps leave the equipment state unchanged.
3. Install `requirements-dev.txt`, run `python -m pytest -q` and check `python check_environment.py`. Verify narrow and desktop layouts for interface changes.
4. Preserve benchmark labels and document changes to command interpretation or equipment policy. Keep user activity, private training files, reports and reviewer submissions out of the commit.
5. Explain what changed, how you tested it and any remaining limitations. Changes to the deployed branch require a separate review.
