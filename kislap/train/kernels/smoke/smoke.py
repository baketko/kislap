# Kislap smoke kernel — proves the Kaggle push → run → output loop works.
import os
import platform
import sys


def main() -> None:
    print("KISLAP_SMOKE_OK")
    print("python:", sys.version.split()[0])
    print("platform:", platform.platform())
    print("cpus:", os.cpu_count())
    print("cwd:", os.getcwd())
    print("files:", sorted(os.listdir("."))[:20])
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
