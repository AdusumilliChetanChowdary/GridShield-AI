# GridShield AI · Render preview

This branch runs a research simulator with a public demo and a separate private operator account. Its public page illustrates a charging decision. All simulations use fictional data. No service connects to physical equipment. The academic documents, expert review materials, saved account databases and private research records stay outside this branch.

## Start on Render

Use one free Python web service and choose the render-preview branch. Use the settings in [render.yaml](render.yaml). For a direct deployment, use Python 3.12, the build command below and the start command shown next. Render supplies PORT, RENDER and RENDER_EXTERNAL_HOSTNAME. Use Render's HTTPS address for this service.

```sh
python restore_weights.py && python -m pip install --only-binary=:all: -r requirements.txt && python -m pip check
python -m hosted.site
```

The build checks all model parts against the recorded digest. The app requires the full trained classifier, the prototype bank and a successful default AC calculation. The health endpoint is /healthz. Each browser demo has its own temporary account and SQLite database. A restart discards activity and invalidates sessions. The login limit applies to this process. Keep the service at a single instance. A free service may sleep.

## Visitor sign-in

Open `/login`, select **Demo account** to fill both fields, then choose **Sign in**. You can also enter **admin** and **Admin@123** manually. The shared login opens a fresh dashboard every time. Anyone with the link can use the demo. No external account, authenticator or password change is required.

Use **Change password** in the sidebar if you want to reopen your temporary demo after signing out. Choose a unique demo-only password of at least eight characters. Sign in again in the same browser with **admin** and that password. This works only while your browser retains the cookie and the workspace is active. Using the shared login starts over. Other visitors keep their own sessions and the shared password stays the same.

The demo expires after 20 minutes of inactivity or a service restart. Signing out without setting a password releases the workspace. Export any results you want to keep before leaving. Use fictional data only. Each demo has a separate session, command log, alert history, simulation and exports. This free preview allows up to 64 simultaneous demo workspaces, each with about 4 MiB for activity.

## Operator sign-in

In a fresh browser session, sign in at `/login` with the username **admin** and the private password configured on Render. The existing `GRIDSHIELD_ACCESS_KEY` setting holds the password so upgrades keep the operator's current sign-in. No authenticator setup or code is required. The public login cannot open the operator workspace.

To change the password, open the service in Render, select **Environment**, edit the value of `GRIDSHIELD_ACCESS_KEY` and choose **Save and deploy**. Use a unique password or passphrase of 15 to 128 printable characters. Spaces inside a passphrase are allowed. Store it in a password manager. Keep it out of Git, logs and screenshots. The service refuses to start without a valid password. There is no public password reset.

Private password checks allow five attempts per minute per workspace. A new operator login ends the previous operator session. Signing out invalidates the session on the server. A restart loads the configured password again and clears temporary simulator data.

## Check sign-in locally

After installing the dependencies and restoring the weights, run `python -m unittest discover -s tests` in a fresh process. The checks use temporary accounts and databases without contacting the live site.

## Evaluation scope

The compact CPU implementation uses the original fine-tuned FP32 weights, tokenizer, classifier and equipment policy. Its predicted intents and labels matched the full reference implementation on 1,856 development cases and a separate 144-case synthetic stress test. On the latter, the hybrid matched 123 labels and rules alone matched 117. Both recorded one false allow. These are synthetic tests. Independent human review remains pending.

## Use and reporting

This research demonstration is unsuitable for infrastructure control. Store no personal or operational data. Report issues privately to the repository owner, with a redacted reproduction. See [LICENSE](LICENSE) and the [model licence](models/minilm/LICENSE).
