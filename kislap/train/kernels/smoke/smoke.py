# Kislap smoke kernel — proves the Kaggle push → run → output loop works.
#
# It is also the *preflight* for the GPU path: a Kaggle session that cannot
# reach the Hub fails 11 hours later inside `pilot_train`, so the one thing
# worth reporting here is whether the HF_TOKEN secret is attached. The check
# never prints the value — only whether it exists and how long it is.
import glob
import os
import platform
import sys


def hf_token_status(roots=("/kaggle/input",)) -> str:
    """Where the token came from, never the token itself.

    Three sources, in the same order ``train_pilot`` uses: the environment,
    a Kaggle secret, then the private ``kislap-secret-relay`` kernel's output
    mounted under ``/kaggle/input``.
    """
    token = os.environ.get("HF_TOKEN")
    if token:
        return f"present (len={len(token)}, via=env)"
    reason = "no secret"
    try:
        from kaggle_secrets import UserSecretsClient

        token = UserSecretsClient().get_secret("HF_TOKEN")
        if token:
            return f"present (len={len(token)}, via=secret)"
        reason = "empty secret"
    except Exception as e:  # noqa: BLE001 — not on Kaggle, or not attached
        reason = type(e).__name__
    for root in roots:
        for path in sorted(glob.glob(os.path.join(root, "*", "hf_token.txt"))):
            try:
                with open(path, encoding="utf-8") as fh:
                    token = fh.read().strip()
            except OSError:
                continue
            if token:
                source = os.path.basename(os.path.dirname(path))
                return f"present (len={len(token)}, via=relay:{source})"
    return f"absent ({reason})"


def main() -> None:
    print("KISLAP_SMOKE_OK")
    print("python:", sys.version.split()[0])
    print("platform:", platform.platform())
    print("cpus:", os.cpu_count())
    print("cwd:", os.getcwd())
    print("files:", sorted(os.listdir("."))[:20])
    print("hf_token:", hf_token_status())
    print("torch:", end=" ")
    try:
        import torch

        print(torch.__version__, "cuda:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("gpu:", torch.cuda.get_device_name(0))
    except Exception as e:  # noqa: BLE001
        print("not installed:", type(e).__name__)
    out = "/kaggle/working/kislap_smoke_result.txt"
    with open(out, "w", encoding="utf-8") as f:
        f.write("KISLAP_SMOKE_OK\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
