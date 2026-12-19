# GridShield AI

[Open the live demo](https://gridshield-ai-preview.onrender.com/) · [Create an account](https://gridshield-ai-preview.onrender.com/register) · [Download the project ZIP](https://github.com/AdusumilliChetanChowdary/GridShield-AI/archive/refs/heads/main.zip)

GridShield AI checks written commands against a simulated distribution feeder. MiniLM helps identify the requested action. Equipment rules check the battery, switches, transformer and protection signals before the simulator calculates the effect of an allowed step.

![GridShield AI diagram showing command inputs, MiniLM analysis, grid simulation and normal, invalid and malicious results](static/gridshield-overview.webp)

## Try a command

1. Create a separate account with a display name, a test email address and a unique demo password of at least eight characters. Email serves as a login identifier. The app sends no mail and offers no email recovery.
2. Open **Command Detection** and try “Charge the battery” with an idle battery at 50% charge and healthy equipment.
3. Change the battery charge to 95% and try the same command. The upper limit now blocks charging.
4. Use **Grid Simulation** to preview a step. Check **Command Logs** and **Security Alerts** to see how the simulator recorded the decision.

Use fictional scenarios only. GridShield has no connection to physical grid equipment. The label *malicious* indicates a policy violation and says nothing about the operator’s motives.

## Run on your computer

Download and extract the full ZIP, or clone the repository. Use **64-bit Python 3.12**. The first setup needs internet access for Python dependencies. The trained model and public benchmarks are included.

| Platform | First setup | Launch |
| --- | --- | --- |
| Windows | Double-click `setup_windows.bat` | Double-click `run_app.bat` |
| Linux | `sh setup.sh` | `sh run_app.sh` |

Open [the local homepage](http://127.0.0.1:5000/) if the browser does not open automatically. Keep the terminal running and press Ctrl+C to stop. In VS Code, select the Python interpreter in the project's `.venv` folder.

The web demo and local app have separate accounts. Register once in each environment you use. Local accounts stay in a SQLite database under `private/`. The **Change password** link updates only the signed-in account. Simulation activity and the latest web evaluation expire after 20 minutes of inactivity or a restart. Download any results you need before leaving.

For a temporary classroom demo use `run_demo.bat` or `sh run_demo.sh`. It opens port 5001 and discards the demo accounts on shutdown. For separate local account stores, use `run_profile.bat` or `python app.py --profile lab1` in the activated environment.

### Manual setup

Run these commands inside a fresh Python 3.12 virtual environment in the project root.

```sh
python -m pip install --only-binary=:all: -r requirements.txt
python -m pip check
python restore_weights.py
python scripts/prepare_benchmarks.py
python check_environment.py
python app.py
```

The setup scripts join the 29 [weight files](weights/) and verify the resulting encoder before startup. They also expand seven compressed CSV files into `data/` for the command-line tools. The web app reads the compressed benchmarks directly.

## Measure performance

**Model Performance** offers eight dataset selections. The initial page shows a labelled example. Run an evaluation to replace it in your workspace. **Run 3,600-row comparison** uses rules for the main scores and also measures the MiniLM hybrid and component models. Select a nonzero count in the confusion matrix to inspect the corresponding commands, equipment states and decision rules.

On the 1,856-row synthetic regression set, the hybrid matched 1,856 reference labels and rules alone matched 1,845. The set contains 264 normalized command forms inspected during development. Independent expert validation is pending. The optional published comparison uses different inputs and cannot establish superiority.

For a repeatable offline report, activate the environment and run the following commands.

```sh
python scripts/evaluate_model.py --ablations --paper-reference
python scripts/verify_report.py
python scripts/audit_runs.py
```

The [benchmark index](benchmarks/index.json) records the selections, input checksums and aggregate overlap counts. Custom files without matching audit data receive an unknown overlap value. Reports and raw predictions from the offline commands stay under `reports/`.

## Test and maintain

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
python scripts/check_model.py
```

| Directory | Contents |
| --- | --- |
| [hosted](hosted/) | Account registration, isolated workspaces, CPU inference and performance pages |
| [src](src/) | Command interpretation, equipment rules, power-flow simulation, evaluation and reporting |
| [templates](templates/) and [static](static/) | Application templates, styles, JavaScript and images |
| [models](models/) and [weights](weights/) | MiniLM configuration, trained classifier, prototype model and encoder parts |
| [benchmarks](benchmarks/) | Public synthetic data and an example run |
| [scripts](scripts/) and [tests](tests/) | Setup checks, benchmark tools, optional training code and automated tests |

## Hosting and privacy

The public demo runs the [render-preview branch](https://github.com/AdusumilliChetanChowdary/GridShield-AI/tree/render-preview) with [Render settings](render.yaml). The default branch includes the local launchers and additional offline tools. Publishing to `main` leaves the running Render service unchanged. The hosted service uses `python -m hosted.site` and checks `/healthz`. Keep its database connection in Render.

The preview uses a fresh [Neon Free](https://neon.com/pricing) PostgreSQL database. Visitors with an account on the old Render database need to register once more. No previous account records are imported. Local accounts remain separate.

For hosting, prepare a dedicated database with [accounts.sql](hosted/accounts.sql) as database owner. Use a separate application role for reading accounts, registering users and changing passwords. Set `GRIDSHIELD_DATABASE_URL` privately in Render to the direct Neon connection URL. The web service verifies the TLS certificate and hostname. Opening the homepage or checking service health does not open a database connection. [Render Free](https://render.com/docs/free) may sleep when idle. Both providers have usage limits and availability can change.

The public release contains the trained model, runnable application, setup scripts and approved benchmarks. Training records, academic documents, reviewer materials and user data stay private.

[Security](SECURITY.md) · [Troubleshooting](SUPPORT.md) · [Optional training](TRAINING.md) · [Contributing](CONTRIBUTING.md) · [Rights](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
