# Security policy

This repository distributes a research simulator for fictional commands and equipment states. Never connect the demonstration service to control hardware, utility networks or operational credentials.

## Report a problem privately

If the repository's Security tab offers **Report a vulnerability**, use that option. Otherwise contact the maintainer privately. If no private channel is available, request one in a public issue without disclosing the problem.

Include the branch and commit, operating system, Python version, affected screen, expected behaviour and steps using synthetic data. Remove cookies, passwords, database addresses, private reports and personal details. Do not test other people's accounts.

## Account and data handling

- Use a separate demo password. The app uses the supplied email as an identifier and does not verify mailbox ownership. No email recovery is available.
- The local launcher listens only on `127.0.0.1`. Use local HTTP only on the same computer. Never expose that port through a tunnel or public proxy.
- Render uses a separate HTTPS entry point with its configured host, a PostgreSQL account store and temporary simulator workspaces. A restart expires existing sessions and activity.
- Keep `private/`, `data/`, `reports/`, local credentials, training inputs and reviewer files outside Git. Inspect staged changes before publishing.
- Use `python check_environment.py` to verify the installed model, synthetic inputs, simulator and homepage. Restore changed model parts from a trusted checkout.
