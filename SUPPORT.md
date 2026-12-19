# Troubleshooting

| Symptom | What to do |
| --- | --- |
| Missing pandas, pandapower, Waitress or another package | Run the setup script in the extracted project root. Select the new `.venv` in VS Code and run the matching launcher. |
| A model part is missing | Extract the entire repository including `weights/`, then run `python restore_weights.py`. Move any custom encoder to a private backup first. |
| A CSV is missing | Run `python scripts/prepare_benchmarks.py`. Move edited copies out of `data/` before restoring the public files. |
| Port 5000 is occupied | In the activated environment run `python app.py --port 5050 --open`. |
| A local login fails after using the website | Register a separate local account. Check whether you selected a named profile or a disposable demo. |
| The online evaluation is busy | One benchmark runs at a time. Wait briefly and retry. Existing saved results stay available in the active workspace. |

For a software issue, include your operating system, Python version, selected dataset, steps with synthetic data and redacted error wording. See the [security policy](SECURITY.md) before sharing details.
