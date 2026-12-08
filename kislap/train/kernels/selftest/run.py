# Kislap self-test (Kaggle GPU kernel).
#
# The phone has no torch/numpy, so every PyTorch claim in kislap/train/ is
# unverified locally. This kernel verifies them on real hardware:
#
#   A. model builds, param count matches the blueprint, fwd/bwd works,
#      zero-init residuals and the embed-scale/soft-cap formulas hold
#   B. chunked cross-entropy == naive F.cross_entropy (incl. ignore_index,
#      soft-cap)
#   C. RoPE and attention masks match kislap/model/reference.py exactly
#   D. SDPA is_causal == manual causal attention; bool-mask semantics correct;
#      native GQA == materialised K/V repeats
#   E. gradient checkpointing is numerically equivalent to the plain path
#   F. fp16 autocast + GradScaler + Muon actually reduce the loss; the
#      optimizer param groups exclude embeddings from weight decay
#   G. uint16 shards load and shift correctly (ShardLoader)
#   H. tokenizer roundtrip, specials are single tokens, ids fit uint16
#   I. the save/resume checkpoint format round-trips under the safe
#      unpickler (weights_only=True) — pretrain.py's resume path
#   J. the torch KV decoder reproduces the training forward exactly
#      (prefill, step across cache growth and local-window trims) — what
#      makes a published checkpoint servable
#
# Exits non-zero if any check fails, and writes selftest.json/md.
import json
import math
import os
import random
import traceback
import urllib.request
from array import array
from dataclasses import asdict

import torch

from kislap.config import KislapConfig
from kislap.model import reference
from kislap.train import pretrain
from kislap.train.model_torch import (
    KislapTorch,
    apply_rope,
    build_attention_mask,
    chunked_lm_loss,
    rope_tables_torch,
    softcap_logits,
)

WORK = "/kaggle/working"
RESULTS = []


def check(name, fn):
    try:
        detail = fn()
        RESULTS.append({"check": name, "ok": True, "detail": detail})
        print(json.dumps({"check": name, "ok": True, "detail": detail}), flush=True)
    except Exception as e:  # noqa: BLE001
        RESULTS.append(
            {
                "check": name,
                "ok": False,
                "error": f"{type(e).__name__}: {e}",
                "trace": traceback.format_exc()[-1200:],
            }
        )
        print(json.dumps({"check": name, "ok": False, "error": f"{type(e).__name__}: {e}"}), flush=True)


# ---------------------------------------------------------------------------
# A. model
# ---------------------------------------------------------------------------


def _micro():
    return KislapConfig.micro()


def t_param_count():
    cfg = KislapConfig.pilot()
    model = KislapTorch(cfg)
    got = model.num_params()
    want = cfg.param_count()
    assert got == want, f"torch params {got} != blueprint {want}"
    return {"params": got}


def t_forward_backward():
    torch.manual_seed(0)
    cfg = _micro()
    model = KislapTorch(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, cfg.max_seq_len))
    logits, loss = model(idx)
    assert logits.shape == (2, cfg.max_seq_len, cfg.vocab_size), logits.shape
    assert loss is None
    _, loss = model(idx[:, :-1], idx[:, 1:])
    assert loss is not None and torch.isfinite(loss), loss
    loss.backward()
    # With zero-init residuals the first step only trains wo/w2 and the
    # embedding table; the rest of the block is still an identity map.
    assert model.embed.weight.grad is not None
    for i, block in enumerate(model.blocks):
        assert block.attn.wo.weight.grad is not None, f"block {i} wo"
        assert block.mlp.w2.weight.grad is not None, f"block {i} w2"
    # After one step every parameter must receive a gradient.
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                p.add_(p.grad, alpha=-0.02)
    model.zero_grad(set_to_none=True)
    _, loss = model(idx[:, :-1], idx[:, 1:])
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"no grad for {missing[:5]}"
    return {"loss": round(float(loss), 4), "grads": "all after 1 step"}


def t_zero_init_residual():
    """Zero-init wo/w2 must make every block an identity at step 0."""
    torch.manual_seed(21)
    cfg = _micro()
    model = KislapTorch(cfg)
    worst = max(
        max(float(b.attn.wo.weight.abs().max()), float(b.mlp.w2.weight.abs().max()))
        for b in model.blocks
    )
    assert worst == 0.0, f"residual projections not zero: {worst}"
    idx = torch.randint(0, cfg.vocab_size, (2, cfg.max_seq_len))
    with torch.no_grad():
        logits, _ = model(idx)
        # A zero-init block computes x + 0, so the whole stack must equal the
        # 0-layer model: final_norm(embed(x)) @ embed.T.
        want = torch.nn.functional.linear(model.norm(model.embed(idx)), model.embed.weight)
    err = float((logits - want).abs().max())
    assert err < 1e-6, f"blocks are not identity at init (err {err})"
    _, loss = model(idx[:, :-1], idx[:, 1:])
    uniform = math.log(cfg.vocab_size)
    return {
        "identity_err": err,
        "init_loss": round(float(loss), 6),
        "ln_vocab": round(uniform, 6),
        "delta_from_uniform": round(float(loss) - uniform, 6),
    }


def t_embed_scale_and_softcap():
    """Embedding scale and logit soft-cap must match their formulas exactly."""
    from dataclasses import replace

    torch.manual_seed(22)
    base = _micro()
    cap = 0.05
    cfg = replace(base, embed_scale=math.sqrt(base.dim), logit_softcap=cap)
    model = KislapTorch(cfg)
    idx = torch.randint(0, cfg.vocab_size, (1, cfg.max_seq_len))

    model.cfg = replace(cfg, logit_softcap=0.0)
    raw, _ = model(idx)
    model.cfg = cfg
    capped, _ = model(idx)
    want = cap * torch.tanh(raw / cap)
    formula_err = float((capped - want).abs().max())
    assert formula_err < 1e-6, f"softcap formula mismatch {formula_err}"
    assert float(capped.abs().max()) <= cap + 1e-6

    model.cfg = replace(cfg, embed_scale=1.0, logit_softcap=0.0)
    plain, _ = model(idx)
    model.cfg = replace(cfg, logit_softcap=0.0)
    scaled, _ = model(idx)
    delta = float((plain - scaled).abs().max())
    assert delta > 0.0, "embedding scale had no effect"
    return {
        "softcap_formula_err": formula_err,
        "max_logit": round(float(capped.abs().max()), 6),
        "embed_scale_delta": round(delta, 6),
    }


# ---------------------------------------------------------------------------
# B. chunked loss
# ---------------------------------------------------------------------------


def t_chunked_loss_matches_naive():
    torch.manual_seed(1)
    V, T, D = 97, 64, 32
    hidden = torch.randn(2, T, D, requires_grad=True)
    weight = torch.randn(V, D, requires_grad=True)
    targets = torch.randint(0, V, (2, T))
    naive_logits = torch.nn.functional.linear(hidden, weight)
    naive = torch.nn.functional.cross_entropy(naive_logits.view(-1, V), targets.view(-1))
    fast = chunked_lm_loss(hidden, weight, targets, logit_budget=128)
    rel = abs(float(fast) - float(naive)) / max(1e-9, abs(float(naive)))
    assert rel < 1e-5, f"chunked {float(fast)} vs naive {float(naive)} rel={rel}"
    fast.backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()
    return {"naive": round(float(naive), 6), "chunked": round(float(fast), 6), "rel": rel}


def t_chunked_loss_ignore_index():
    torch.manual_seed(2)
    V, T, D = 61, 40, 16
    hidden = torch.randn(1, T, D)
    weight = torch.randn(V, D)
    targets = torch.randint(0, V, (1, T))
    targets[0, ::3] = -1  # masked positions
    naive_logits = torch.nn.functional.linear(hidden, weight)
    naive = torch.nn.functional.cross_entropy(
        naive_logits.view(-1, V), targets.view(-1), ignore_index=-1
    )
    fast = chunked_lm_loss(hidden, weight, targets, logit_budget=64)
    rel = abs(float(fast) - float(naive)) / max(1e-9, abs(float(naive)))
    assert rel < 1e-5, f"{float(fast)} vs {float(naive)}"
    return {"naive": round(float(naive), 6), "chunked": round(float(fast), 6)}


def t_chunked_loss_softcap():
    """The soft-capped loss must equal naive CE on soft-capped logits."""
    torch.manual_seed(23)
    V, T, D = 53, 32, 16
    hidden = torch.randn(2, T, D)
    weight = torch.randn(V, D)
    targets = torch.randint(0, V, (2, T))
    cap = 3.0
    logits = torch.nn.functional.linear(hidden, weight)
    capped = cap * torch.tanh(logits / cap)
    naive = torch.nn.functional.cross_entropy(capped.view(-1, V), targets.view(-1))
    fast = chunked_lm_loss(hidden, weight, targets, logit_budget=64, softcap=cap)
    rel = abs(float(fast) - float(naive)) / max(1e-9, abs(float(naive)))
    assert rel < 1e-5, f"softcap loss {float(fast)} vs {float(naive)} rel={rel}"
    return {"naive": round(float(naive), 6), "chunked": round(float(fast), 6), "rel": rel}


# ---------------------------------------------------------------------------
# C. parity with the stdlib reference
# ---------------------------------------------------------------------------


def _parity_cfg():
    """Small config that exercises every branch of the architecture.

    4 layers with the (local, local, local, global) pattern and ``nope_every=4``
    means layer 3 is both the global layer *and* a NoPE layer, so one config
    covers causal, sliding-window, RoPE and NoPE attention, GQA, QK-norm,
    SwiGLU and the tied head.
    """
    return KislapConfig(
        name="parity",
        vocab_size=97,
        dim=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        ffn_hidden=128,
        rms_norm_eps=1e-6,
        rope_theta=10_000.0,
        local_window=8,
        max_seq_len=32,
        tie_embeddings=True,
        use_qk_norm=True,
        nope_every=4,
        layer_pattern=("local", "local", "local", "global"),
    )


def _copy_weights_into_reference(ref, model):
    """Move a torch state_dict into the stdlib reference model."""
    sd = model.state_dict()
    ref.embedding = sd["embed.weight"].tolist()
    ref.final_norm = sd["norm.weight"].tolist()
    for i, layer in enumerate(ref.layers):
        p = f"blocks.{i}."
        layer["attn_norm"] = sd[p + "attn_norm.weight"].tolist()
        layer["q"] = sd[p + "attn.wq.weight"].tolist()
        layer["k"] = sd[p + "attn.wk.weight"].tolist()
        layer["v"] = sd[p + "attn.wv.weight"].tolist()
        layer["o"] = sd[p + "attn.wo.weight"].tolist()
        layer["q_norm"] = sd[p + "attn.q_norm.weight"].tolist()
        layer["k_norm"] = sd[p + "attn.k_norm.weight"].tolist()
        layer["mlp_norm"] = sd[p + "mlp_norm.weight"].tolist()
        layer["w1"] = sd[p + "mlp.w1.weight"].tolist()
        layer["w3"] = sd[p + "mlp.w3.weight"].tolist()
        layer["w2"] = sd[p + "mlp.w2.weight"].tolist()
    return ref


def t_full_forward_parity():
    """The torch model must compute the same function as the stdlib oracle.

    This is the check that makes every other torch claim mean something: the
    reference is the spec, and if the two implementations disagree, the
    trained model is not the model that was designed.
    """
    results = {}
    from dataclasses import replace

    for label, overrides in (
        ("base", {}),
        ("embed_scale+softcap", {"embed_scale": 8.0, "logit_softcap": 30.0}),
    ):
        torch.manual_seed(31)
        cfg = replace(_parity_cfg(), **overrides)
        model = KislapTorch(cfg)
        ref = _copy_weights_into_reference(reference.ReferenceKislap(cfg, seed=0), model)
        ids = torch.randint(0, cfg.vocab_size, (2, 16)).tolist()
        with torch.no_grad():
            got, _ = model(torch.tensor(ids, dtype=torch.long))
        want = ref.forward(ids)
        worst = 0.0
        agree = 0
        total = 0
        for b in range(len(ids)):
            for p in range(len(ids[b])):
                g = got[b, p].tolist()
                w = want[b][p]
                worst = max(worst, max(abs(a - c) for a, c in zip(g, w)))
                agree += int(max(range(len(g)), key=lambda i: g[i]) == max(range(len(w)), key=lambda i: w[i]))
                total += 1
        assert worst < 1e-3, f"[{label}] reference/torch logits differ by {worst}"
        assert agree == total, f"[{label}] argmax disagreement {total - agree}/{total}"
        results[label] = {"max_abs_err": worst, "argmax_agree": f"{agree}/{total}"}
    return results


def t_softcap_logits_loss_agreement():
    """The logits a caller sees must be the logits the loss was computed on."""
    from dataclasses import replace

    torch.manual_seed(32)
    cfg = replace(_parity_cfg(), logit_softcap=30.0)
    model = KislapTorch(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 16))
    x, y = idx[:, :-1], idx[:, 1:]

    with torch.no_grad():
        # return_logits=True is the contract for "logits alongside a loss":
        # with targets alone the model returns (None, loss) by design.
        logits, loss = model(x, y, return_logits=True)
    manual = torch.nn.functional.cross_entropy(
        logits.reshape(-1, cfg.vocab_size), y.reshape(-1)
    )
    rel = abs(float(loss) - float(manual)) / max(1e-9, abs(float(manual)))
    assert rel < 1e-5, f"fp32 loss {float(loss)} != CE(logits) {float(manual)} rel={rel}"
    assert logits.dtype == torch.float32, f"soft-capped logits came back as {logits.dtype}"

    # Under fp16 autocast the soft-cap must still be evaluated in fp32 and the
    # returned logits must be the same values the loss path saw.
    if torch.cuda.is_available():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            model.cfg = replace(cfg, logit_softcap=0.0)
            raw16, _ = model(x, y, return_logits=True)
            model.cfg = cfg
            capped16, loss16 = model(x, y, return_logits=True)
        expected = softcap_logits(raw16, cfg.logit_softcap)
        cap_err = float((capped16 - expected).abs().max())
        assert cap_err == 0.0, f"softcap path diverged from the helper ({cap_err})"
        assert capped16.dtype == torch.float32, "fp16 path returned fp16 logits"
        manual16 = torch.nn.functional.cross_entropy(
            capped16.reshape(-1, cfg.vocab_size), y.reshape(-1)
        )
        rel16 = abs(float(loss16) - float(manual16)) / max(1e-9, abs(float(manual16)))
        # Chunked vs full-sequence matmuls differ at fp16 kernel granularity.
        assert rel16 < 5e-3, f"fp16 loss {float(loss16)} != CE(logits) {float(manual16)}"
    else:
        cap_err = None
        rel16 = None
    return {"fp32_rel": rel, "fp16_rel": rel16, "fp16_softcap_helper_err": cap_err}


def t_rope_matches_reference():
    head_dim, theta, seq = 8, 10000.0, 5
    cos, sin = reference.rope_tables(seq, head_dim, theta)
    v = [random.uniform(-1, 1) for _ in range(head_dim)]
    want = reference.apply_rope(v, cos[3], sin[3])
    x = torch.tensor(v, dtype=torch.float64).view(1, 1, 1, head_dim)
    table = torch.arange(seq, dtype=torch.float64)
    idx = torch.arange(head_dim // 2, dtype=torch.float64)
    angles = table[:, None] / (theta ** (2.0 * idx / head_dim))[None, :]
    got = apply_rope(
        x.expand(1, seq, 1, head_dim).contiguous(), angles.cos(), angles.sin()
    )[0, 3, 0].tolist()
    err = max(abs(a - b) for a, b in zip(got, want))
    assert err < 1e-9, f"rope mismatch {err}"
    return {"max_abs_err": err}


def t_mask_matches_reference():
    cfg = _micro()
    for kind in ("local", "global"):
        mask = build_attention_mask(cfg.max_seq_len, kind, cfg.local_window, "cpu")
        assert mask.dtype == torch.bool and mask.shape == (cfg.max_seq_len,) * 2
        for q in range(cfg.max_seq_len):
            for k in range(cfg.max_seq_len):
                want = reference.attention_allowed(q, k, kind, cfg.local_window)
                assert bool(mask[q, k]) == want, f"{kind} ({q},{k}) {bool(mask[q,k])} != {want}"
        # causal sanity
        assert bool(mask[0, 0]) and not bool(mask[0, 1])
    return {"kinds": ["local", "global"], "seq": cfg.max_seq_len}


# ---------------------------------------------------------------------------
# D4/D5: the Phase D local-attention backends must agree with the sdpa
# baseline, which C3 has already pinned to the stdlib oracle. These run the
# WHOLE model per backend — same weights, same input — so window geometry,
# head broadcast and NoPE/RoPE interactions are all covered at once.
# ---------------------------------------------------------------------------


def t_local_backends_agree():
    from dataclasses import replace

    from kislap.train import model_torch as mt

    torch.manual_seed(11)
    # A window of 8 over a 37-token sequence exercises partial head/tail
    # chunks, the first-chunk causal case and at least one interior chunk.
    cfg = replace(_micro(), local_window=8, max_seq_len=64)
    idx = torch.randint(0, cfg.vocab_size, (1, 37))
    logits = {}
    for backend in ("sdpa", "chunked", "flex"):
        if backend == "flex" and not mt._FLEX_AVAILABLE:
            logits["flex"] = None
            continue
        # IDENTICAL weights per backend: reseed before each construction —
        # a single seed before the loop gave every model different inits,
        # and the "divergence" was just different weights (two T4 runs
        # reproduced the same 0.70 delta because the wrong comparison was
        # deterministic).
        torch.manual_seed(11)
        m = KislapTorch(replace(cfg, attn_backend=backend))
        m.eval()
        with torch.no_grad():
            lg, _ = m(idx, return_logits=True)  # forward returns (logits, loss)
        logits[backend] = lg
    skipped = [b for b, o in logits.items() if o is None]
    if skipped:
        return {"skipped": skipped, "note": "FlexAttention unavailable on this torch"}
    # single-head control: isolates the chunk/geometry from any GQA head
    # mapping — if chunked diverges here too, the chunk math itself is wrong;
    # if it agrees, the divergence lives in the head broadcast.
    # head_dim re-set so dim == n_heads*head_dim still holds at 1 head
    sh_cfg = replace(cfg, attn_backend="chunked", n_heads=1, n_kv_heads=1,
                     head_dim=cfg.dim)
    torch.manual_seed(11)
    m_sh = KislapTorch(sh_cfg)
    m_sh.eval()
    with torch.no_grad():
        lg_sh, _ = m_sh(idx, return_logits=True)
    sh_cfg_sdpa = replace(cfg, n_heads=1, n_kv_heads=1, head_dim=cfg.dim)
    torch.manual_seed(11)
    m_sh_sdpa = KislapTorch(sh_cfg_sdpa)
    m_sh_sdpa.eval()
    with torch.no_grad():
        lg_sh_sdpa, _ = m_sh_sdpa(idx, return_logits=True)
    sh_err = float((lg_sh_sdpa - lg_sh).abs().max())

    for other in ("chunked", "flex"):
        err = float((logits["sdpa"] - logits[other]).abs().max())
        assert err < 5e-4, (f"{other} diverged from sdpa: max|Δlogit|={err}; "
                            f"single-head control err={sh_err:.2e}")
    return {
        "max_err_chunked": float((logits["sdpa"] - logits["chunked"]).abs().max()),
        "max_err_flex": float((logits["sdpa"] - logits["flex"]).abs().max()),
        "single_head_err": sh_err,
        "seq": 37, "window": 8,
    }


def t_large_context_no_mask():
    """At 32k with a non-sdpa backend, NO (T, T) mask may be built and the
    model must still train a step — this is the memory wall Phase D exists
    to remove (the sdpa path needs ~2 GiB of bool masks per forward here).

    use_gqa_sdpa=False is part of the finding: on T4/sm75,
    SDPA(enable_gqa=True) dispatches to the NAIVE materializing kernel at
    large T (a 32 GiB allocation attempt at 32k, then the N17 fallback), so
    the large-context stages must run with GQA expansion + the
    memory-efficient path instead. enable_gqa stays fine at training sizes
    (D3 pins it at 1024).
    """
    from dataclasses import replace

    if not torch.cuda.is_available():
        return "skipped: no CUDA"
    torch.manual_seed(5)
    cfg = replace(KislapConfig.pilot(), attn_backend="chunked",
                  max_seq_len=32768, use_gqa_sdpa=False)
    model = KislapTorch(cfg, grad_checkpointing=True).cuda()
    muon, adamw = model.configure_optimizers(0.01, 0.001, 0.1)
    idx = torch.randint(0, cfg.vocab_size, (1, 32768), device="cuda")
    targets = idx.clone()
    # pre-shift to match the model's (inputs, shifted-targets) contract —
    # passing unshifted targets lets the model copy the input token, which
    # makes the reported loss meaninglessly low
    inputs, targets = idx[:, :-1], idx[:, 1:]
    scaler = torch.amp.GradScaler("cuda")
    model.train()
    with torch.autocast("cuda", dtype=torch.float16):
        _, loss = model(inputs, targets)
    assert math.isfinite(float(loss)), f"non-finite loss at 32k: {loss}"
    scaler.scale(loss).backward()
    scaler.step(muon)
    scaler.step(adamw)
    scaler.update()
    # and the mask cache must be empty — nothing materialised
    assert not model._mask_cache, (
        f"non-sdpa backend materialised masks: {list(model._mask_cache)}"
    )
    # ...and the banded chunk masks that DO exist must stay band-sized. The
    # old check only looked at the model cache, so a regression that made the
    # banded masks (T, T) would have passed silently (audit R10).
    from kislap.train import model_torch as mt

    banded = list(mt._BANDED_MASK_CACHE.items())
    assert banded, "the chunked local-attention path never ran"
    for key, mask in banded:
        window_k, q_len, kv_len, _d, _dev = key
        assert mask.shape == (q_len, kv_len), (key, mask.shape)
        assert q_len <= window_k and kv_len <= 2 * window_k - 1, (
            f"banded mask is not banded: {key}")
    # The step must actually have moved the weights: a forward that silently
    # no-op'd would still satisfy everything above.
    nonempty = [p for p in model.parameters() if p.grad is not None]
    assert nonempty, "backward produced no gradients"
    assert any(float(p.grad.abs().sum()) > 0 for p in nonempty), (
        "every gradient is zero at 32k")
    return {"seq": 32768, "loss": round(float(loss), 4),
            "backend": "chunked", "use_gqa_sdpa": False,
            "mask_cache_entries": len(model._mask_cache),
            "banded_masks": len(banded),
            "max_kv_len": max(k[2] for k, _ in banded)}


# ---------------------------------------------------------------------------
# D. SDPA semantics
# ---------------------------------------------------------------------------


def _manual_attention(q, k, v):
    d = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d)
    T = q.size(-2)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(causal, float("-inf"))
    return torch.softmax(scores, dim=-1) @ v


def t_sdpa_is_causal():
    torch.manual_seed(3)
    B, H, T, D = 1, 2, 6, 8
    q, k, v = (torch.randn(B, H, T, D, dtype=torch.float64) for _ in range(3))
    got = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    want = _manual_attention(q, k, v)
    err = float((got - want).abs().max())
    assert err < 1e-10, f"is_causal mismatch {err}"
    return {"max_abs_err": err}


def t_sdpa_bool_mask_semantics():
    """True = participates. A mask of all-True must equal unmasked attention."""
    torch.manual_seed(4)
    B, H, T, D = 1, 2, 5, 8
    q, k, v = (torch.randn(B, H, T, D, dtype=torch.float64) for _ in range(3))
    all_true = torch.ones(T, T, dtype=torch.bool)
    masked = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=all_true)
    plain = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    err = float((masked - plain).abs().max())
    assert err < 1e-12, f"all-True mask != unmasked ({err})"
    # and a strictly-causal bool mask must match is_causal
    causal = ~torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    a = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=causal)
    b = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    err2 = float((a - b).abs().max())
    assert err2 < 1e-12, f"bool causal mask != is_causal ({err2})"
    return {"all_true_err": err, "causal_equiv_err": err2}


def t_gqa_equivalence():
    """Native SDPA GQA must equal materialised K/V repeats, end to end."""
    from dataclasses import replace

    torch.manual_seed(24)
    B, H, KV, T, D = 2, 8, 2, 7, 16
    q = torch.randn(B, H, T, D)
    k = torch.randn(B, KV, T, D)
    v = torch.randn(B, KV, T, D)
    rep = H // KV
    want = torch.nn.functional.scaled_dot_product_attention(
        q, k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1), is_causal=True
    )
    got = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, is_causal=True, enable_gqa=True
    )
    kernel_err = float((got - want).abs().max())
    assert kernel_err < 1e-6, f"GQA kernel mismatch {kernel_err}"

    cfg = _micro()
    torch.manual_seed(25)
    native = KislapTorch(replace(cfg, use_gqa_sdpa=True))
    materialised = KislapTorch(replace(cfg, use_gqa_sdpa=False))
    materialised.load_state_dict(native.state_dict())
    idx = torch.randint(0, cfg.vocab_size, (1, cfg.max_seq_len))
    with torch.no_grad():
        a, _ = native(idx)
        b, _ = materialised(idx)
    model_err = float((a - b).abs().max())
    assert model_err < 1e-6, f"model-level GQA mismatch {model_err}"
    return {
        "kernel_err": kernel_err,
        "model_err": model_err,
        "native_backend": not native.blocks[0].attn._gqa_unavailable,
    }


# ---------------------------------------------------------------------------
# E. checkpointing equivalence
# ---------------------------------------------------------------------------


def t_checkpointing_equivalence():
    torch.manual_seed(5)
    cfg = _micro()
    idx = torch.randint(0, cfg.vocab_size, (2, cfg.max_seq_len))

    def run(use_ckpt):
        torch.manual_seed(5)
        m = KislapTorch(cfg, grad_checkpointing=use_ckpt)
        m.train()
        _, loss = m(idx[:, :-1], idx[:, 1:])
        loss.backward()
        grads = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}
        return float(loss), grads

    l1, g1 = run(False)
    l2, g2 = run(True)
    assert abs(l1 - l2) < 1e-4, f"loss {l1} vs {l2}"
    assert set(g1) == set(g2), "different grad sets"
    worst = max((float((g1[n] - g2[n]).abs().max()) for n in g1), default=0.0)
    assert worst < 1e-4, f"grad divergence {worst}"
    return {"loss_plain": round(l1, 6), "loss_ckpt": round(l2, 6), "max_grad_diff": worst}


# ---------------------------------------------------------------------------
# F. optimizer path
# ---------------------------------------------------------------------------


def t_training_reduces_loss():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(7)
    cfg = _micro()
    model = KislapTorch(cfg, grad_checkpointing=False).to(device)
    muon, adamw = model.configure_optimizers(
        lr_matrix=0.02, lr_other=0.002, weight_decay=0.0
    )
    use_fp16 = device == "cuda"
    amp_dtype = torch.float16 if use_fp16 else torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    gen = torch.Generator().manual_seed(11)
    data = torch.randint(0, cfg.vocab_size, (4, cfg.max_seq_len), generator=gen)

    def step_batch(b):
        x, y = b[:, :-1].to(device), b[:, 1:].to(device)
        with torch.autocast(device_type=device, dtype=amp_dtype, enabled=use_fp16):
            _, loss = model(x, y)
        return loss

    model.train()
    first = None
    last = None
    for i in range(8):
        b = data[i % 4 : i % 4 + 1]
        muon.zero_grad(set_to_none=True)
        adamw.zero_grad(set_to_none=True)
        loss = step_batch(b)
        scaler.scale(loss).backward()
        scaler.unscale_(muon)
        scaler.unscale_(adamw)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(muon)
        scaler.step(adamw)
        scaler.update()
        v = float(loss.detach())
        if first is None:
            first = v
        last = v
        assert math.isfinite(v), f"non-finite loss at step {i}"
    assert last < first, f"loss did not decrease ({first} -> {last})"
    return {"first": round(first, 4), "last": round(last, 4), "device": device, "fp16": use_fp16}


def t_muon_step_descends():
    torch.manual_seed(8)
    from kislap.train.model_torch import Muon

    target = torch.randn(16, 16)
    w = torch.nn.Parameter(torch.zeros(16, 16))
    opt = Muon([w], lr=0.05, momentum=0.9)
    losses = []
    for _ in range(10):
        opt.zero_grad(set_to_none=True)
        loss = ((w - target) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert losses[-1] < losses[0], f"muon did not descend: {losses[0]} -> {losses[-1]}"
    return {"first": round(losses[0], 5), "last": round(losses[-1], 5)}


def _ns5_reference(g, steps=5, eps=1e-7):
    """The published Newton–Schulz quintic, restated (KellerJordan/Muon).

    Deliberately a second, independent copy: importing the implementation's
    own ``zeropower_via_newtonschulz5`` compared it against itself, so the
    coefficients could be wrong and the check would still pass (audit R9).
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.float() / (g.float().norm() + eps)
    transposed = g.size(0) > g.size(1)
    if transposed:
        x = x.T
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * a_mat @ a_mat
        x = a * x + b_mat @ x
    return x.T if transposed else x


def t_muon_matches_reference():
    """Muon must implement EMA + Nesterov + NS5 + max(1, rows/cols)^0.5.

    Both shapes are checked: ``12x8`` exercises the sqrt(rows/cols) > 1 scale
    and the NS transpose branch, ``8x12`` exercises the clamped scale and the
    non-transposed branch. The old single ``8x12`` case had scale == 1.0, so
    the scaling rule was never actually tested (audit R9).
    """
    torch.manual_seed(9)
    from kislap.train.model_torch import Muon

    lr, mu = 0.05, 0.9
    errors = {}
    for rows, cols in ((12, 8), (8, 12)):
        p0 = torch.randn(rows, cols)
        g1 = torch.randn(rows, cols)
        g2 = torch.randn(rows, cols)
        p = torch.nn.Parameter(p0.clone())
        opt = Muon([p], lr=lr, momentum=mu, nesterov=True)

        scale = max(1.0, rows / cols) ** 0.5

        p.grad = g1.clone()
        opt.step()
        buf = (1 - mu) * g1
        upd = torch.lerp(g1, buf, mu)
        want1 = p0 - lr * _ns5_reference(upd) * scale
        err1 = float((p.detach() - want1).abs().max())

        p.grad = g2.clone()
        opt.step()
        buf = (1 - mu) * g2 + mu * buf
        upd = torch.lerp(g2, buf, mu)
        want2 = want1 - lr * _ns5_reference(upd) * scale
        err2 = float((p.detach() - want2).abs().max())

        assert err1 < 1e-5 and err2 < 1e-5, (
            f"muon mismatch at {rows}x{cols}: {err1}, {err2}")
        errors[f"{rows}x{cols}"] = {"step1_err": err1, "step2_err": err2}
    return errors


def t_optimizer_groups():
    """Embeddings must be excluded from weight decay; every param appears once."""
    from dataclasses import replace

    cfg = _micro()
    model = KislapTorch(cfg)
    groups = model.optimizer_groups()
    assert "embed.weight" in groups["adamw_no_decay"], groups["adamw_no_decay"]
    assert all("embed" not in n for n in groups["muon"])
    assert "blocks.0.attn.wq.weight" in groups["muon"]
    assert "blocks.0.attn_norm.weight" in groups["adamw_no_decay"]
    total = sum(len(v) for v in groups.values())
    assert total == len(list(model.parameters())), (total, len(list(model.parameters())))

    muon, adamw = model.configure_optimizers(0.01, 0.001, 0.1)
    assert muon.param_groups[0]["weight_decay"] == 0.1, "Muon lost weight decay"
    assert all(g["weight_decay"] == 0.0 for g in adamw.param_groups), "norms/embeds decayed"
    assert sum(len(g["params"]) for g in adamw.param_groups) == len(groups["adamw_no_decay"])

    untied = KislapTorch(replace(cfg, tie_embeddings=False))
    assert "lm_head.weight" in untied.optimizer_groups()["adamw_no_decay"]
    # ...with an untied head *and* the ablation flag, the head is decayed.
    decayed = KislapTorch(replace(cfg, tie_embeddings=False, wd_exclude_embeddings=False))
    assert "lm_head.weight" in decayed.optimizer_groups()["adamw_decay"]
    _, d_opt = decayed.configure_optimizers(0.01, 0.001, 0.1)
    assert sorted(g["weight_decay"] for g in d_opt.param_groups) == [0.0, 0.1]
    return {
        "groups": {k: len(v) for k, v in groups.items()},
        "muon_wd": muon.param_groups[0]["weight_decay"],
        "adamw_wd": sorted({g["weight_decay"] for g in adamw.param_groups}),
    }


# ---------------------------------------------------------------------------
# G. shard loading
# ---------------------------------------------------------------------------


def t_shard_loader():
    d = os.path.join(WORK, "selftest_shards")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "toy_00000.bin")
    toks = array("H", [i % 1000 for i in range(4096)])
    with open(path, "wb") as f:
        toks.tofile(f)
    loader = pretrain.ShardLoader(d, seq_len=64, seed=0)
    x, y = loader.batch(4, "cpu")
    assert x.shape == (4, 64) and y.shape == (4, 64), (x.shape, y.shape)
    assert x.is_contiguous() and y.is_contiguous()
    assert torch.equal(x[:, 1:], y[:, :-1]), "targets are not input shifted by one"
    # One shard, so the cheaper uniform path (audit F4).
    assert loader.weights is None, "a single shard should not need weights"

    # A residue shard must not get a full shard's sampling weight: the 4B
    # corpus ends three slices with a few hundred tokens (audit F4), and
    # uniform choice would replay those tokens and shift the mixture.
    big = os.path.join(d, "big_00000.bin")
    with open(big, "wb") as f:
        array("H", [i % 1000 for i in range(40960)]).tofile(f)
    mixed = pretrain.ShardLoader(d, seq_len=64, seed=0)
    assert mixed.weights is not None, "unequal shards must be weighted by size"
    by_size = {int(s.size): float(w) for s, w in zip(mixed.shards, mixed.weights)}
    assert abs(by_size[40960] / by_size[4096] - 10.0) < 1e-9, by_size
    assert abs(float(mixed.weights.sum()) - 1.0) < 1e-12
    assert mixed.total == 4096 + 40960, mixed.total
    return {"x": list(x.shape), "shift_ok": True,
            "weights": {str(k): round(v, 4) for k, v in by_size.items()}}


# ---------------------------------------------------------------------------
# H. tokenizer
# ---------------------------------------------------------------------------


def t_tokenizer():
    from tokenizers import Tokenizer

    # The shipping vocabulary is 32k (ADR 0006); the selftest verifies the
    # tokenizer the corpus will actually use.
    url = "https://huggingface.co/Caasiyatnilab/kislap-tokenizers/resolve/main/bpe32k.json"
    path = os.path.join(WORK, "bpe32k.json")
    urllib.request.urlretrieve(url, path)
    tok = Tokenizer.from_file(path)
    text = "Kislap ay isang maliit na modelo. It prints JSON, then stops."
    enc = tok.encode(text)
    back = tok.decode(enc.ids)
    assert back == text, f"roundtrip mismatch: {back!r}"
    vocab = tok.get_vocab_size()
    assert vocab <= 65535, f"vocab {vocab} does not fit uint16"
    assert max(enc.ids) < 65535
    for special in ("<|bos|>", "<|eos|>", "<|think|>", "</|think|>"):
        ids = tok.encode(special).ids
        assert len(ids) == 1, f"{special} is {len(ids)} tokens: {ids}"
    return {"vocab": vocab, "chars_per_token": round(len(text) / len(enc.ids), 2)}


# ---------------------------------------------------------------------------
# I. checkpoint round-trip under the safe unpickler
# ---------------------------------------------------------------------------


def t_checkpoint_roundtrip():
    """pretrain.py's save/resume format must survive ``weights_only=True``.

    The resume path now loads with the safe unpickler so a hostile .pt under
    /kaggle/input cannot execute code. That only works because the checkpoint
    holds tensors, primitives and plain-int RNG state — the numpy PCG64
    bit-generator state is ints, not arrays. This check pins that claim on
    the hardware that actually resumes runs.
    """
    import numpy as np

    cfg = _micro()
    model = KislapTorch(cfg)
    muon, adamw = model.configure_optimizers(0.01, 0.001, 0.1)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    data_rng = np.random.default_rng(1337)

    state = {
        "model": model.state_dict(),
        "muon": muon.state_dict(),
        "adamw": adamw.state_dict(),
        "scaler": scaler.state_dict(),
        "step": 123,
        "tokens": 123 * 64,
        "config": asdict(cfg),
        "rng": {
            "numpy": data_rng.bit_generator.state,
            "torch": torch.get_rng_state(),
            "cuda": None,
        },
    }
    path = os.path.join(WORK, "selftest_ckpt.pt")
    torch.save(state, path)
    # map_location must not matter to the safe unpickler; pretrain.py resumes
    # with weights_only=True and the same call shape.
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    assert int(loaded["step"]) == 123
    assert int(loaded["tokens"]) == 123 * 64
    assert loaded["config"]["vocab_size"] == cfg.vocab_size
    for k, v in model.state_dict().items():
        assert torch.equal(loaded["model"][k], v), f"model state mismatch: {k}"
    assert muon.state_dict()["param_groups"][0]["lr"] == loaded["muon"]["param_groups"][0]["lr"]
    # the numpy bit-generator state must restore into a live Generator
    g1 = np.random.default_rng()
    g2 = np.random.default_rng()
    g1.bit_generator.state = loaded["rng"]["numpy"]
    g2.bit_generator.state = loaded["rng"]["numpy"]
    assert int(g1.integers(0, 1 << 30)) == int(g2.integers(0, 1 << 30))
    os.remove(path)
    return {"step": int(loaded["step"]), "params": model.num_params()}


# ---------------------------------------------------------------------------

def t_torch_kv_parity():
    """The torch KV decoder (kislap/train/kv_cache.py) must reproduce the
    training forward exactly — prefill, step across cache growth, and step
    across a local-window trim. This is what makes the published checkpoints
    servable: the same weights, the same logits, O(1) work per token.

    fp32 / CPU on purpose: the comparison is against the eager forward, not
    a kernel, so any tolerance here is rounding, not physics.
    """
    from dataclasses import replace

    from kislap.train import kv_cache

    # One global layer and one local layer: the old micro preset is all-local,
    # so the "global layers keep all" side of the cache check never ran
    # (audit R11).
    cfg = replace(KislapConfig.micro(), layer_pattern=("global", "local"))
    model = KislapTorch(cfg).eval()
    dec = kv_cache.TorchIncrementalKislap(model)
    g = torch.Generator().manual_seed(7)
    window = cfg.local_window or 8
    # Long enough to cross several local-window trims; short enough to be fast.
    prompt_len = 3 * window + 2
    ids = torch.randint(0, cfg.vocab_size, (1, prompt_len), generator=g)[0].tolist()
    with torch.no_grad():
        full, _ = model(torch.tensor([ids]), return_logits=True)
    rows = dec.prefill(ids)
    # The micro config has 256 tokens, so comparing the whole row is cheap;
    # probing 3 columns could miss an error anywhere else (audit R11).
    probes = tuple(range(cfg.vocab_size))
    err_prefill = max(
        abs(rows[p][v] - float(full[0, p, v]))
        for p in range(prompt_len) for v in probes
    )
    assert err_prefill < 1e-4, f"prefill parity broken: {err_prefill}"

    # Step parity: each new token must match a full re-run over the whole
    # sequence — including steps taken after a trim already happened — and
    # the greedy choice (the sampler's argmax) must agree too.
    err_step = 0.0
    argmax_agree = 0
    steps = 4
    seq = list(ids)
    for _ in range(steps):
        nxt = int(torch.randint(0, cfg.vocab_size, (1,), generator=g))
        row = dec.step(nxt)
        seq.append(nxt)
        with torch.no_grad():
            full2, _ = model(torch.tensor([seq]), return_logits=True)
        err_step = max(
            err_step,
            max(abs(row[v] - float(full2[0, -1, v])) for v in probes),
        )
        argmax_agree += int(int(row.index(max(row))) == int(full2[0, -1].argmax()))
    assert err_step < 1e-4, f"step parity broken: {err_step}"
    assert argmax_agree == steps, f"greedy disagreement: {argmax_agree}/{steps}"

    # Local layers must be trimmed to the window; global layers keep all.
    # Asserting only the local side left a global layer that wrongly trimmed
    # passing the check (audit R11).
    kinds = cfg.layer_types()
    entries = dec.cache_entries()
    for li, kind in enumerate(kinds):
        if kind == "local":
            assert entries[li] <= window, (
                f"local layer {li} not trimmed: {entries[li]} entries")
        else:
            assert entries[li] == prompt_len + steps, (
                f"global layer {li} trimmed: {entries[li]} != "
                f"{prompt_len + steps}")
    return {
        "prompt_len": prompt_len,
        "max_err_prefill": err_prefill,
        "max_err_step": err_step,
        "greedy_agree": f"{argmax_agree}/{steps}",
        "cache_entries": entries,
    }


def t_reconfigure_policy():
    """A runtime-policy change must reach every constructed Attention module.

    Swapping ``model.cfg`` alone left ``attn_backend``/``use_gqa`` frozen at
    construction; at >=16k that silently ran the SDPA path with
    ``attn_mask=None`` (non-causal local layers) while the probe believed it
    was on the chunked backend. This check proves the seam is real: the
    reconfigured model is numerically identical to a freshly built one.
    """
    from dataclasses import replace

    cfg = KislapConfig.micro()
    model = KislapTorch(replace(cfg, attn_backend="sdpa",
                                use_gqa_sdpa=True)).eval()
    new = replace(cfg, attn_backend="chunked", use_gqa_sdpa=False,
                  max_seq_len=256, rope_pos_scale=0.5)
    model.reconfigure(new)
    backends = sorted({b.attn.attn_backend for b in model.blocks})
    assert backends == ["chunked"], f"backend not applied: {backends}"
    assert not any(b.attn.use_gqa for b in model.blocks), "GQA still on"

    fresh = KislapTorch(new).eval()
    fresh.load_state_dict(model.state_dict())
    g = torch.Generator().manual_seed(11)
    ids = torch.randint(0, cfg.vocab_size, (1, 64), generator=g)
    with torch.no_grad():
        a, _ = model(ids, return_logits=True)
        b, _ = fresh(ids, return_logits=True)
    err = float((a - b).abs().max())
    assert err < 1e-6, f"reconfigure changed the model: max_err={err}"

    try:
        model.reconfigure(replace(new, n_layers=cfg.n_layers + 1))
    except ValueError:
        refused = True
    else:
        refused = False
    assert refused, "reconfigure accepted a weight-shape change"
    return {"backends": backends, "gqa": False, "max_err": err,
            "shape_change": "refused"}


def t_rope_identity():
    """pos_scale=1.0 must be bit-identical, and !=1.0 must change the table."""
    a, b = rope_tables_torch(64, 8, 1e6, "cpu")
    c, d = rope_tables_torch(64, 8, 1e6, "cpu", pos_scale=1.0)
    assert torch.equal(a, c) and torch.equal(b, d), "1.0 is not identity"
    e, f = rope_tables_torch(64, 8, 1e6, "cpu", pos_scale=0.5)
    assert not torch.equal(a, e), "pos_scale=0.5 did not change the table"
    return {"identity_exact": True, "scale_changes": True}


def t_kv_pos_scale_parity():
    """The cached decoder must apply PI too (the d007d3a fix, behaviourally)."""
    from dataclasses import replace

    from kislap.train import kv_cache

    cfg = replace(KislapConfig.micro(), rope_pos_scale=0.5)
    model = KislapTorch(cfg).eval()
    dec = kv_cache.TorchIncrementalKislap(model)
    g = torch.Generator().manual_seed(13)
    ids = torch.randint(0, cfg.vocab_size, (1, 17), generator=g)[0].tolist()
    with torch.no_grad():
        full, _ = model(torch.tensor([ids]), return_logits=True)
    rows = dec.prefill(ids)
    err = max(
        abs(rows[p][v] - float(full[0, p, v]))
        for p in range(len(ids))
        for v in (0, cfg.vocab_size // 2, cfg.vocab_size - 1)
    )
    assert err < 1e-4, f"KV pos_scale parity broken: {err}"
    return {"pos_scale": 0.5, "max_err": err}


def t_rope_cache_key():
    """theta and pos_scale are part of the cache key: no stale tables."""
    from dataclasses import replace

    cfg = KislapConfig.micro()
    model = KislapTorch(cfg).eval()
    a, _ = model._rope(16, torch.device("cpu"))
    model.cfg = replace(cfg, rope_theta=1e4)
    b, _ = model._rope(16, torch.device("cpu"))
    assert not torch.equal(a, b), "theta change reused stale RoPE tables"
    model.cfg = replace(cfg, rope_pos_scale=0.5)
    c, _ = model._rope(16, torch.device("cpu"))
    assert not torch.equal(a, c), "pos_scale change reused stale RoPE tables"
    return {"theta_rebuilds": True, "scale_rebuilds": True}


def t_logits_at():
    """Selective head positions must equal the full logits at those rows."""
    cfg = KislapConfig.micro()
    model = KislapTorch(cfg).eval()
    g = torch.Generator().manual_seed(17)
    ids = torch.randint(0, cfg.vocab_size, (1, 23), generator=g)
    positions = [0, 7, 22]
    with torch.no_grad():
        full, _ = model(ids, return_logits=True)
        part, _ = model(ids, return_logits=True, logits_at=positions)
    err = float((part[0] - full[0, positions]).abs().max())
    assert err < 1e-5, f"logits_at mismatch: {err}"
    return {"max_err": err, "positions": positions}


def t_checkpoint_factory_roundtrip():
    """A training checkpoint must load back with its config and train_seq_len.

    This is the non-tokenizer half of ``chat_model_from_checkpoint``: the
    loader rebuilds the exact architecture from the saved config and keeps
    the honest training length (the probe labels its baseline with it).
    """
    import os
    import tempfile
    from dataclasses import asdict

    from kislap.train.kv_cache import TorchIncrementalKislap, load_checkpoint

    cfg = KislapConfig.micro()
    model = KislapTorch(cfg).eval()
    state = {
        "model": model.state_dict(),
        "config": asdict(cfg),
        "train_seq_len": 1024,
        "step": 7,
    }
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as fh:
        path = fh.name
    try:
        torch.save(state, path)
        loaded, got_cfg, got_state = load_checkpoint(path, "cpu")
    finally:
        os.unlink(path)
    assert got_state.get("train_seq_len") == 1024, "train_seq_len lost"
    assert got_cfg.dim == cfg.dim and got_cfg.vocab_size == cfg.vocab_size
    dec = TorchIncrementalKislap(loaded)
    g = torch.Generator().manual_seed(19)
    ids = torch.randint(0, cfg.vocab_size, (1, 5), generator=g)[0].tolist()
    rows = dec.prefill(ids)
    assert len(rows) == len(ids) and len(rows[0]) == cfg.vocab_size
    return {"train_seq_len": got_state["train_seq_len"],
            "vocab": got_cfg.vocab_size, "prefill_rows": len(rows)}


CHECKS = [
    ("A1_param_count", t_param_count),
    ("A2_forward_backward", t_forward_backward),
    ("A3_zero_init_residual", t_zero_init_residual),
    ("A4_embed_scale_softcap", t_embed_scale_and_softcap),
    ("B1_chunked_loss", t_chunked_loss_matches_naive),
    ("B2_ignore_index", t_chunked_loss_ignore_index),
    ("B3_softcap_loss", t_chunked_loss_softcap),
    ("C1_rope_parity", t_rope_matches_reference),
    ("C2_mask_parity", t_mask_matches_reference),
    ("C3_full_forward_parity", t_full_forward_parity),
    ("C4_softcap_logits_loss", t_softcap_logits_loss_agreement),
    ("D1_sdpa_is_causal", t_sdpa_is_causal),
    ("D2_sdpa_bool_mask", t_sdpa_bool_mask_semantics),
    ("D3_gqa_equivalence", t_gqa_equivalence),
    ("D4_local_backends_agree", t_local_backends_agree),
    ("D5_large_context_no_mask", t_large_context_no_mask),
    ("E1_checkpoint_equiv", t_checkpointing_equivalence),
    ("F1_loss_decreases", t_training_reduces_loss),
    ("F2_muon_descends", t_muon_step_descends),
    ("F3_muon_reference", t_muon_matches_reference),
    ("F4_optimizer_groups", t_optimizer_groups),
    ("G1_shard_loader", t_shard_loader),
    ("H1_tokenizer", t_tokenizer),
    ("I1_checkpoint_roundtrip", t_checkpoint_roundtrip),
    ("J1_torch_kv_parity", t_torch_kv_parity),
    ("J2_reconfigure_policy", t_reconfigure_policy),
    ("J3_rope_identity", t_rope_identity),
    ("J4_kv_pos_scale_parity", t_kv_pos_scale_parity),
    ("J5_rope_cache_key", t_rope_cache_key),
    ("J6_logits_at", t_logits_at),
    ("J7_checkpoint_factory_roundtrip", t_checkpoint_factory_roundtrip),
]


def main() -> int:
    print(
        json.dumps(
            {
                "event": "start",
                "torch": torch.__version__,
                "cuda": torch.cuda.is_available(),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            }
        ),
        flush=True,
    )
    for name, fn in CHECKS:
        check(name, fn)

    failed = [r for r in RESULTS if not r["ok"]]
    # A check that returns "skipped: ..." did not execute. Counting it as a
    # pass would make the CPU report read "30/30" when D5 never ran; the
    # honest report separates executed from skipped.
    skipped = [r for r in RESULTS if r["ok"]
               and isinstance(r.get("detail"), str)
               and r["detail"].startswith("skipped")]
    executed = len(RESULTS) - len(skipped)
    report = {
        "torch": torch.__version__,
        "total": len(RESULTS),
        "executed": executed,
        "passed": executed - len(failed),
        "skipped": len(skipped),
        "failed": len(failed),
        "checks": RESULTS,
    }
    with open(os.path.join(WORK, "selftest.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    skipped_names = {r["check"] for r in skipped}
    summary = (f"torch {torch.__version__} | {report['passed']}/{executed} "
               f"executed passed, {len(skipped)} skipped")
    lines = ["# Kislap self-test", "", summary, "",
             "| check | ok | detail |", "|---|---|---|"]
    for r in RESULTS:
        detail = r.get("detail") if r["ok"] else r.get("error")
        status = ("skip" if r["check"] in skipped_names
                  else ("yes" if r["ok"] else "NO"))
        lines.append(f"| {r['check']} | {status} | {detail} |")
    with open(os.path.join(WORK, "selftest.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    print(json.dumps({"event": "done", "failed": len(failed)}), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
