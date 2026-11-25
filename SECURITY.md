# Security policy

## What this repo handles

- **Credentials**: Kaggle `KGAT_` tokens, Hugging Face tokens, NVIDIA NIM keys.
  They live only in `~/.kislap/vault.json` (0600, atomic writes) or opencode's own
  credential store. They must never appear in git, logs, issues, or test fixtures.
- **Remote execution**: Kaggle kernels run our bundled source with internet access.
  Treat anything in `kislap/train/kernels/` as public code.
- **Local server**: Kislap Console binds `127.0.0.1` only.

## Console threat model

Binding to loopback is not access control. The server therefore:

- rejects requests whose `Host` is not the loopback server (DNS rebinding),
- rejects cross-site `Origin` headers (CSRF),
- requires `Content-Type: application/json` on state-changing POSTs
  (non-simple CORS request),
- caps request bodies at 64 KB and never returns stored values (lengths only).

If you add a route, keep those invariants and add a test.

## Never put a secret in a pushed kernel

`scripts/kaggle_run.py --env KEY=VALUE` writes the value into the **source
code** of the kernel it pushes. Kaggle's `kernels_push` payload has no secret
field and no API operation attaches a secret to a kernel version, while
`kernels_pull` retrieves the pushed `blob.source`. A credential passed through
`--env` is therefore a credential published, and it also lands in your shell
history and the process list.

`kislap/train/secrets.py` refuses to push when a variable name or value looks
like a credential, and only variable *names* are ever printed. Attach secrets
in the Kaggle web UI (Settings > Secrets) and read them with `os.environ`
inside the kernel — the kernel code needs no change.

## Reporting

Open a private report to the maintainer rather than a public issue. Include the
affected file, a reproduction, and the impact. Do not paste real tokens — rotate
them first.

## Rotating a leaked credential

1. Revoke it at the provider (Kaggle → Settings → API; HF → Settings → Tokens;
   NVIDIA → NGC keys).
2. `python3 scripts/set_credential.py <name>` to store the replacement.
3. Check `git log -S'<prefix>'` and the audit trail for exposure.
