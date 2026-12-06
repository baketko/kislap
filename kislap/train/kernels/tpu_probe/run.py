# Kislap TPU probe (Kaggle TPU v5e-8, internet on).
#
# The question is not "does it run" — it is "is XLA fast enough to be worth a
# port". So this runs the *real* thing: ``KislapTorch`` at the pilot preset
# (52,932,352 params), the *real* optimizer split (Muon for 2D block matrices,
# AdamW for embeddings/norms, built by ``configure_optimizers``), the *real*
# training forward (chunked cross-entropy + autocast), and the *real* local
# attention geometry — at two seq lengths, on every attn_backend XLA can run.
#
# ids are random and the loss is meaningless. Nothing is trained, nothing is
# saved. It is a clock.
#
# The gate, written down **before** the number was known so the number cannot
# move it:
#
#   single-chip tok/s >= 40k  -> port. 8 chips at 85% = 270k+ tok/s, and
#                                275M @ 5.5B tokens lands under a week.
#   15k .. 40k                -> port only if the 275M target is real; at the
#                                53M scale the port costs more than it buys.
#   < 15k                     -> below the measured 2xT4 anchor; drop it.
#
# Read ``projection`` in the output, never the raw single-chip number alone.
#
# Run: python3 scripts/kaggle_run.py tpu_probe --tpu \
#        --bundle kislap/config.py,kislap/train/model_torch.py
import json
import os
import subprocess
import sys
import time
import traceback

# PJRT is the only TPU client in torch_xla 2.x; it must be set before the
# first torch_xla import or the runtime comes up as XRT and xla_device() lies.
os.environ.setdefault("PJRT_DEVICE", "TPU")

SEQ = int(os.environ.get("KISLAP_PROBE_SEQ", "1024"))
BATCH = int(os.environ.get("KISLAP_PROBE_BATCH", "16"))
STEPS = int(os.environ.get("KISLAP_PROBE_STEPS", "20"))
WARMUP = 2

# The measured 2xT4 anchor this has to beat (see docs/model-card-pilot-200m.md):
# 8,040 tok/s on one T4. Two T4s at ~1.7x DDP efficiency = ~13,700.
T4X2_ANCHOR = 13_700


def log(**kw):
    print(json.dumps(kw), flush=True)


RESULT_PATH = "/kaggle/working/tpu_probe.json"


def _write_result(payload: dict) -> None:
    """The artifact, written on every exit path — including "no TPU".

    A failed probe that leaves no file is indistinguishable from a probe that
    never ran, and the next person has to re-read the log to learn the same
    thing. The file is the answer.
    """
    try:
        with open(RESULT_PATH, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        log(event="wrote", path=RESULT_PATH)
    except OSError as exc:
        log(event="warn", error=f"could not write {RESULT_PATH}: {exc}")


# ---- runtime setup -------------------------------------------------------


def machine() -> dict:
    """What this box actually is, in terms a reader can check.

    The first probe run failed with "torch_xla could not be imported or
    installed" after 70 seconds of pip, which says nothing: it is consistent
    with a TPU image that lost its wheels *and* with a kernel that was never
    given a TPU at all. Those need opposite responses, so the probe records
    the hardware first and names the difference.

    A TPU VM exposes at least one of: ``/dev/accel*``, a PCI device from
    vendor ``0x1ae0`` (Google), or an importable ``libtpu``. Kaggle's TPU
    image additionally preinstalls ``torch_xla``; the plain image does not and
    runs Python 3.13.
    """
    info = {
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "accel_dev": sorted(os.listdir("/dev/accel"))
        if os.path.isdir("/dev/accel") else None,
        "google_pci": _google_pci_devices(),
        "libtpu": _importable("libtpu"),
        "torch_xla": _importable("torch_xla"),
    }
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = bool(torch.cuda.is_available())
    except Exception as exc:  # noqa: BLE001
        info["torch"] = f"absent: {type(exc).__name__}: {exc}"
    info["tpu_hardware"] = bool(
        info["accel_dev"] or info["google_pci"] or info["libtpu"]
    )
    return info


def _importable(module: str) -> bool:
    try:
        __import__(module)
        return True
    except Exception:  # noqa: BLE001
        return False


def _google_pci_devices():
    """PCI vendor ids of 0x1ae0 = Google (TPU). Empty on CPU/GPU images."""
    found = []
    base = "/sys/bus/pci/devices"
    try:
        names = sorted(os.listdir(base))
    except OSError:
        return found
    for name in names:
        try:
            with open(os.path.join(base, name, "vendor"), encoding="ascii") as fh:
                if fh.read().strip().lower() == "0x1ae0":
                    found.append(name)
        except OSError:
            continue
    return found


def _import_xla(allow_install: bool = True):
    """Import torch_xla, installing the matching wheel only if it is absent.

    Kaggle's TPU image already ships a matched torch + torch_xla pair. Pinning
    a version here would fight that image, so the first attempt is a plain
    import; the install is a fallback and uses the libtpu index, which is what
    the torch_xla README documents for TPU VMs.

    Installing is gated on ``allow_install`` because on a machine with no TPU
    the wheel cannot work: pip would spend a minute fetching a megabyte-scale
    package and then fail at import, which reads like a torch_xla bug instead
    of "this kernel was not given a TPU". The caller passes the hardware
    verdict, so the failure is named correctly.
    """
    try:
        import torch_xla
        return torch_xla
    except ImportError:
        pass
    if not allow_install:
        return None
    attempts = [
        [sys.executable, "-m", "pip", "install", "-q", "torch_xla[tpu]"],
        [sys.executable, "-m", "pip", "install", "-q", "torch_xla[tpu]",
         "-f", "https://storage.googleapis.com/libtpu-releases/index.html"],
    ]
    for cmd in attempts:
        log(event="setup", action="installing torch_xla", cmd=" ".join(cmd))
        subprocess.run(cmd, check=False)
        try:
            import torch_xla
            return torch_xla
        except ImportError:
            continue
    return None


def _sync():
    """Force the lazy graph to execute.

    ``torch_xla.sync()`` replaced ``xm.mark_step()`` in 2.5; both are kept
    because the Kaggle image has been on several versions.
    """
    import torch_xla
    sync = getattr(torch_xla, "sync", None)
    if sync is not None:
        sync()
        return
    import torch_xla.core.xla_model as xm
    xm.mark_step()


def _device_count():
    try:
        from torch_xla import runtime
        return int(runtime.global_device_count())
    except Exception:  # noqa: BLE001
        return 0


# ---- the bench -----------------------------------------------------------


def bench(backend: str, seq: int, batch: int, steps: int, warmup: int):
    """Train ``steps`` steps and return the measured throughput, or an error.

    Returns ``{"tok_per_s": float, "ms_per_step": float}`` or
    ``{"error": "..."}`` — never raises, because one backend failing must not
    hide the number from the others.
    """
    import torch
    from dataclasses import replace

    from kislap.config import KislapConfig
    from kislap.train.model_torch import KislapTorch

    # replace(), not attribute assignment: the backend string is validated in
    # __post_init__, and a typo must fail loudly instead of silently falling
    # back to sdpa geometry.
    cfg = replace(KislapConfig.pilot(), attn_backend=backend)
    try:
        import torch_xla.core.xla_model as xm
        dev = xm.xla_device()
    except Exception as exc:  # noqa: BLE001
        return {"error": f"no xla device: {type(exc).__name__}: {exc}"}

    torch.manual_seed(0)
    model = KislapTorch(cfg).to(dev)
    params = model.num_params()
    muon, adamw = model.configure_optimizers(
        lr_matrix=0.01, lr_other=0.001, weight_decay=0.1
    )
    ids = torch.randint(0, cfg.vocab_size, (batch, seq + 1), device=dev)
    x, y = ids[:, :-1].contiguous(), ids[:, 1:].contiguous()

    # Autocast on XLA is spelled torch.autocast("xla", ...). If the image is
    # too old for it, the fallback is a bf16 model — the destination of every
    # bf16 training run anyway — and that is recorded in the result.
    amp = None
    try:
        amp = torch.autocast("xla", dtype=torch.bfloat16)
        with amp:
            _, probe = model(x, y)
        _sync()
        del probe
    except Exception as exc:  # noqa: BLE001
        amp = None
        model = model.to(torch.bfloat16)
        log(event="amp", backend=backend,
            note=f"autocast unavailable ({type(exc).__name__}); using bf16 params")

    def one_step():
        if amp is not None:
            with amp:
                _, loss = model(x, y)
        else:
            _, loss = model(x, y)
        loss.backward()
        muon.step()
        adamw.step()
        muon.zero_grad(set_to_none=True)
        adamw.zero_grad(set_to_none=True)
        _sync()
        return float(loss.detach())

    try:
        for _ in range(warmup):
            one_step()                 # also pays the first compile
        t0 = time.perf_counter()
        for _ in range(steps):
            one_step()
        dt = time.perf_counter() - t0
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-1200:]}

    tokens = steps * batch * seq
    return {
        "tok_per_s": tokens / dt,
        "ms_per_step": 1000.0 * dt / steps,
        "params": params,
        "amp": "autocast-xla-bf16" if amp is not None else "bf16-params",
        "tokens_per_step": batch * seq,
    }


def main() -> int:
    m = machine()
    log(event="machine", **m)
    torch_xla = _import_xla(allow_install=bool(m["tpu_hardware"]))
    if torch_xla is None:
        # Two very different situations share one symptom; say which one it is.
        if not m["tpu_hardware"]:
            error = ("this kernel was not given a TPU: no /dev/accel device, "
                     "no Google PCI device, no libtpu. Check the accelerator "
                     "(and Kaggle's identity verification) before re-running.")
            verdict = "no-tpu"
        else:
            error = ("TPU hardware is present but torch_xla could not be "
                     "imported or installed")
            verdict = "xla-unavailable"
        log(event="fatal", error=error)
        _write_result({"verdict": verdict, "machine": m, "error": error})
        return 2
    import torch
    n_dev = _device_count()
    log(event="runtime", torch=torch.__version__,
        torch_xla=getattr(torch_xla, "__version__", "?"),
        pjrt=os.environ.get("PJRT_DEVICE"), devices=n_dev,
        seq=SEQ, batch=BATCH, steps=STEPS)

    # "flex" needs Triton, which does not exist on XLA. It is listed only to
    # record that it was *considered* and why it is absent, not silently
    # skipped.
    results = {}
    for backend in ("sdpa", "chunked"):
        if SEQ > 1024 and backend == "sdpa":
            # A materialised (T, T) mask at long seq is the thing Phase D
            # exists to avoid; measuring it here would measure the wrong path.
            results[backend] = {"skipped": "materialised mask at long seq"}
            continue
        log(event="bench", backend=backend, seq=SEQ, batch=BATCH)
        results[backend] = bench(backend, SEQ, BATCH, STEPS, WARMUP)
        log(event="bench-done", backend=backend, **results[backend])
        if "tok_per_s" in results[backend]:
            per_chip = results[backend]["tok_per_s"]
            results[backend]["projection_8chip"] = per_chip * 8 * 0.85
            results[backend]["vs_t4x2"] = per_chip / T4X2_ANCHOR
            log(event="projection", backend=backend,
                per_chip=round(per_chip, 1),
                eight_chip=round(per_chip * 8 * 0.85, 1),
                vs_t4x2=round(per_chip / T4X2_ANCHOR, 2))

    if SEQ <= 1024:
        # Same tokens/step, twice the sequence: does the local-window path
        # actually pay off at 2k, or does XLA flatten it?
        log(event="bench", backend="chunked", seq=SEQ * 2, batch=BATCH // 2)
        results["chunked@2x"] = bench("chunked", SEQ * 2, max(1, BATCH // 2),
                                      STEPS, WARMUP)
        log(event="bench-done", backend="chunked@2x", **results["chunked@2x"])

    best = max((r.get("tok_per_s", 0.0) for r in results.values()), default=0.0)
    if best >= 40_000:
        verdict = "port"
    elif best >= 15_000:
        verdict = "port-only-for-275m"
    else:
        verdict = "drop"

    out = {"seq": SEQ, "batch": BATCH, "steps": STEPS, "devices": n_dev,
           "machine": m,
           "t4x2_anchor": T4X2_ANCHOR, "best_single_chip_tok_s": best,
           "verdict": verdict, "results": results}
    log(event="verdict", **{k: out[k] for k in
                            ("best_single_chip_tok_s", "verdict")})
    _write_result(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
