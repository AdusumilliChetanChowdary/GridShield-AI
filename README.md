# GridShield AI · Render preview

This branch runs one research simulator behind an operator sign-in. Its public page illustrates a charging decision. All simulations use fictional data. No service connects to physical equipment. The academic documents, expert review materials, saved account databases and private research records stay outside this branch.

## Start on Render

Use one free Python web service and choose the render-preview branch. Use the settings in [render.yaml](render.yaml). For a direct deployment, use Python 3.12, the build command below and the start command shown next. Render supplies PORT, RENDER and RENDER_EXTERNAL_HOSTNAME. Use Render's HTTPS address for this service.

```sh
python restore_weights.py && python -m pip install --only-binary=:all: -r requirements.txt && python -m pip check
python -m hosted.site
```

The build checks all model parts against the recorded digest. The app requires the full trained classifier, the prototype bank and a successful default AC calculation. The health endpoint is /healthz. One instance holds one temporary account. A restart discards activity and invalidates sessions. The login limit applies to this process. Keep the service at a single instance. A free service may sleep.

## Operator sign-in

Sign in at `/login` with the username **admin** and the private password configured on Render. The existing `GRIDSHIELD_ACCESS_KEY` setting holds the password so upgrades keep the operator's current sign-in. No authenticator setup or code is required. The local classroom login cannot open the hosted simulator.

To change the password, open the service in Render, select **Environment**, edit the value of `GRIDSHIELD_ACCESS_KEY` and choose **Save and deploy**. Use a unique password or passphrase of 15 to 128 printable characters. Spaces inside a passphrase are allowed. Store it in a password manager. Keep it out of Git, logs and screenshots. The service refuses to start without a valid password. There is no public password reset.

The preview limits sign-in attempts to five per minute. A new login ends the previous session. Signing out invalidates the session on the server. A restart loads the configured password again and clears temporary simulator data.

## Check sign-in locally

After installing the dependencies and restoring the weights, run `python -m unittest discover -s tests` in a fresh process. The checks use a temporary account and database without contacting the live site.

## Evaluation scope

The compact CPU implementation uses the original fine-tuned FP32 weights, tokenizer, classifier and equipment policy. Its predicted intents and labels matched the full reference implementation on 1,856 development cases and a separate 144-case synthetic stress test. On the latter, the hybrid matched 123 labels and rules alone matched 117. Both recorded one false allow. These are synthetic tests. Independent human review remains pending.

## Use and reporting

This single-operator demonstration is unsuitable for infrastructure control. Store no personal or operational data. Report issues privately to the repository owner, with a redacted reproduction. See [LICENSE](LICENSE) and the [model licence](models/minilm/LICENSE).
