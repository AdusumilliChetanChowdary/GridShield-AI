# GridShield AI · Render preview

This branch runs one research simulator behind an operator sign-in. Its public page illustrates a charging decision. All simulations use fictional data. No service connects to physical equipment. The academic documents, expert review materials, saved account databases and private research records stay outside this branch.

## Start on Render

Use one free Python web service and choose the render-preview branch. Use the settings in [render.yaml](render.yaml). For a direct deployment, use Python 3.12, the build command below and the start command shown next. Render supplies PORT, RENDER and RENDER_EXTERNAL_HOSTNAME. Use Render's HTTPS address for this service.

```sh
python restore_weights.py && python -m pip install --only-binary=:all: -r requirements.txt && python -m pip check
python -m hosted.site
```

The build checks all model parts against the recorded digest. The app requires the full trained classifier, the prototype bank and a successful default AC calculation. The health endpoint is /healthz. One instance holds one temporary account. A restart discards activity and invalidates sessions. The login budget and authenticator replay guard are local to this process. Keep the service at a single instance. A free service may sleep.

## Operator sign-in

Keep credentials in the Render service's private Environment settings. Never paste them into a repository, log, screenshot or message. The username is **admin**. Use GRIDSHIELD_ACCESS_KEY as the password. Enter GRIDSHIELD_TOTP_SECRET as a manual time-based setup key in an authenticator on a private device. Enter the changing six-digit code on the sign-in screen. A new process waits for a fresh code. A key from the local classroom demo cannot open this service.

Rotate both values in Render to revoke access. Generate a new random URL-safe access key from 32 bytes of entropy and a separate random 32-character Base32 authenticator secret from 20 bytes. Keep your Render account protected and limit who may view Environment values. Save and redeploy. Re-enrol your authenticator with the new value. There is no public registration or password reset. If the operator leaves, rotate credentials before giving anyone else access.

## Evaluation scope

The compact CPU implementation uses the original fine-tuned FP32 weights, tokenizer, classifier and equipment policy. Its predicted intents and labels matched the full reference implementation on 1,856 development cases and a separate 144-case synthetic stress test. On the latter, the hybrid matched 123 labels and rules alone matched 117. Both recorded one false allow. These are synthetic tests. Independent human review remains pending.

## Use and reporting

This single-operator demonstration is unsuitable for infrastructure control. Store no personal or operational data. Report issues privately to the repository owner, with a redacted reproduction. See [LICENSE](LICENSE) and the [model licence](models/minilm/LICENSE).
