# GridShield AI · Render preview

GridShield checks a simulated smart-grid command against its equipment state. The public overview shows an example. The simulator, logs, evaluations and downloads require a registered account. The service has no connection to real equipment.

## Use the preview

1. Open [Register](https://gridshield-ai-preview.onrender.com/register). Enter a display name, an email address and a unique demo-only password of at least eight characters. Confirm it and choose **Register** to open your dashboard.
2. Use [Login](https://gridshield-ai-preview.onrender.com/login) with the same email and password when returning. Email serves only as an identifier. This preview sends no email and provides no email verification or recovery. Use fictional scenarios, a test address and a display name.
3. Use **Change password** in the sidebar to update only your account. This signs that account out on its other devices. There is no guest or shared administrator login.
4. Download results before leaving. Simulation settings are per browser session. Each account has its own temporary activity database with logs, alerts, simulation history and the latest evaluation. Signing out revokes that session. After 20 minutes of inactivity the workspace expires. Use the same account to sign back in after the service restarts.

**Accounts.** The hosted demo uses a fresh [Neon Free](https://neon.com/pricing) database. If you registered on the old Render database, register again once. No previous account records are imported. Sleep and restarts clear sessions and activity. Registrations and password changes stay in PostgreSQL. This single-process preview keeps up to 64 active workspaces with approximately 4 MiB each. It uses salted PBKDF2 password hashes, normalized email lookup digests and per-session tickets. A digest is not a guarantee of anonymity. Do not use real operational data or reuse an important password.

## Evaluate the detector

In **Model Performance**, pick one of eight synthetic dataset selections and choose MiniLM hybrid or rules only. Select the optional same-data comparison for the two main systems and two component tests. The published reference option adds separate synthetic cases alongside the published GloVe figures. Checking the installation leaves saved results intact. One benchmark runs at a time.

**Run 3,600-row comparison** selects the full diagnostic dataset with rules as the main system and both optional comparisons enabled. Choose **Review predictions** to explore all rows, or select any nonzero count in the confusion matrix to inspect the corresponding commands, equipment readings and decision rules. The review uses the same verified CSV as the download. Each new run replaces the previous one, so download any results you want to keep first.

Until the first run, the page labels a shared 3,600-row diagnostic example. Running an evaluation replaces it in your own workspace. The report and CSV links identify the result. Each download is checked against the saved run. Reports include confusion counts, macro metrics, uncertainty, command overlap and evaluation limitations. Input files are losslessly compressed in [benchmarks](benchmarks). The index records SHA-256 for the original CSVs and aggregate overlap counts computed with the private training references.

These datasets were inspected during development. On the 1,856-row regression benchmark, the hybrid matched 1,856 labels and rules alone matched 1,845. A separate archived test on 144 synthetic examples with different wording produced 123 and 117 correct decisions, respectively. Independent expert review is pending. Comparing the published figures on different data cannot establish superiority.

## Start on Render

Use one free Python web service in Singapore with the `render-preview` branch and [render.yaml](render.yaml). Render supplies PORT, RENDER and RENDER_EXTERNAL_HOSTNAME. Use the service’s HTTPS address. The previous operator key and authenticator settings are ignored. Create the table once as database owner with [accounts.sql](hosted/accounts.sql). Give the application role read access to this table, insert access to the account ID, email key, display name and password hash, and update access to only the password hash and version. In Render, set `GRIDSHIELD_DATABASE_URL` to the direct PostgreSQL connection URL for a dedicated Neon database near the web service. Keep the value out of Git. The Blueprint leaves this setting under manual control. The service requires it on Render and verifies the database TLS certificate and hostname.

Public visits and health checks do not require a database connection. If PostgreSQL is unavailable, account actions return HTTP 503 and can be retried. They never fall back to a separate temporary account store.

[Render Free](https://render.com/docs/free) can sleep during inactivity. Both providers have usage limits. The plans do not guarantee uninterrupted availability or permanent free hosting.

```sh
python restore_weights.py && python -m pip install --only-binary=:all: -r requirements.txt && python -m pip check
python -m hosted.site
```

The build verifies the model parts. Startup checks the trained MiniLM classifier and the default AC calculation. The health endpoint is `/healthz`. The compact CPU runtime uses the fine-tuned FP32 weights. To test with synthetic accounts after installation, run `python -m unittest discover -s tests -v` in a fresh process. The tests stay local. To regenerate the shared example explicitly, run `python -m hosted.benchmark`.

Academic documents, the training corpus, reviewer materials and private records stay outside this branch. See [LICENSE](LICENSE) and the [model licence](models/minilm/LICENSE). Report problems privately to the repository owner with a redacted example.
