# Kislap — developer entry points.
# On-device Python is stdlib-only; GPU work runs on Kaggle via scripts/kaggle_run.py.

PY ?= python3
# Public 200M-token pilot checkpoint: the starting weights for `make reason`.
# LR for the seed run: 1e-4 is a typical SFT rate (the kernel's 2e-5 default is
# a *format* fit). Override with `make reason LR=2e-5` to reproduce the first
# low-rate run.
INIT_URL ?= https://huggingface.co/Caasiyatnilab/kislap-pilot/resolve/main/pilot-base-200m/latest.pt
# Steps and learning rate for `make reason`. 1e-4 is a usual SFT rate; the
# kernel's 2e-5 default is a *format* fit and moves the loss too slowly for a
# 200-step seed run. `make reason LR=2e-5` reproduces the slower attempt.
STEPS ?= 400
LR ?= 1e-4

.PHONY: help check test lint smoke secret-check selftest selftest-cpu tokenizers kernels clean tpu-probe tokenize

# Kaggle has no API for kernel secrets (checked: /api/v1/secrets is 404), so the
# Hub token for a private corpus is published once by a *private* relay kernel
# whose only output is hf_token.txt, then mounted into the training kernel as a
# kernel source. The value never enters this repo or a pushed kernel's source.
# Override when the relay lives under another account or slug.
SECRET_KERNEL ?= caasiyatnilab/kislap-secret-relay

help:
	@echo "make check        # compileall + pyflakes + unit tests + smoke (the gate)"
	@echo "make test         # unit tests only"
	@echo "make lint         # pyflakes only"
	@echo "make selftest-cpu # FREE: validate the selftest suite on Kaggle CPU (no GPU quota)"
	@echo "make secret-check # FREE: prove the Hub token is reachable from a kernel"
	@echo "make selftest     # push the GPU self-test kernel (ONLY after selftest-cpu is green)"
	@echo "make tokenizers   # publish tokenizer JSONs to HF (needs vault creds)"
	@echo "make tpu-probe    # 2h TPU spike: is XLA faster than 2xT4? (decision, not a port)"
	@echo "make tokenize     # one corpus slice (JOB=i COUNT=n); free Kaggle CPU session"
	@echo "make kernels      # list kernel folders"

check:
	bash scripts/check.sh

test:
	$(PY) -m unittest discover -s tests -v

lint:
	$(PY) -m pyflakes kislap tests scripts

smoke:
	$(PY) scripts/smoke.py

# Free CPU session: proves the Hub token is reachable *from inside a kernel*.
# Reads the private relay kernel's output through the same three-step lookup
# train_pilot uses, and prints only the source and length, never the value.
secret-check:
	$(PY) scripts/kaggle_run.py smoke --kernel-source $(SECRET_KERNEL) \
	  --timeout-min 20 --no-download

# CPU sessions are free and do not touch the 30h/week GPU quota. Every
# selftest/kernel change is validated here FIRST: the suite self-skips the
# checks that intrinsically need a GPU (D5 32k-fp16, F1 fp16) and runs all
# the logic on CPU. Logic/shape/dtype bugs would be caught here for zero GPU
# minutes; DDP and the 32k step are separate GPU-only checks.
selftest-cpu:
	$(PY) scripts/kaggle_run.py selftest \
	  --bundle kislap/config.py,kislap/model/reference.py,kislap/train/model_torch.py,kislap/train/pretrain.py,kislap/train/kv_cache.py \
	  --timeout-min 60

selftest:
	$(PY) scripts/kaggle_run.py selftest --gpu \
	  --bundle kislap/config.py,kislap/model/reference.py,kislap/train/model_torch.py,kislap/train/pretrain.py,kislap/train/kv_cache.py \
	  --timeout-min 90

# Train + measure the authored reasoning seed on Kaggle (no dataset, no
# credential: the corpus is generated in-kernel from a pinned seed, and the
# holdout accuracy is written to reason_eval.json). Starts from the public
# 200M-token pilot checkpoint.
reason:
	$(PY) scripts/kaggle_run.py sft --gpu --timeout-min 120 \
	  --bundle kislap/config.py,kislap/model/reference.py,kislap/train/model_torch.py,kislap/train/pretrain.py,kislap/train/kv_cache.py,kislap/train/cot_seed.py,kislap/train/sft_examples.py,kislap/train/teachers.py,kislap/train/reason_eval.py,kislap/train/ckpt_hub.py,kislap/train/hf_hub.py \
	  --env KISLAP_INIT_URL=$(INIT_URL) \
	  --env KISLAP_STEPS=$(STEPS) \
	  --env KISLAP_COT=4000 \
	  --env KISLAP_EPOCHS=12 \
	  --env KISLAP_LR_MATRIX=$(LR) \
	  --env KISLAP_LR_OTHER=$(LR) \
	  --env KISLAP_EVAL_COUNT=40

# Train the pilot on Kaggle. `make pilot CORPUS=Caasiyatnilab/kislap-corpus
# CKPT=Caasiyatnilab/kislap-pilot MINUTES=660` fetches the sliced corpus from
# the Hub when no dataset is attached and keeps the checkpoint there, so a run
# that needs more than one session resumes instead of restarting. The Hub
# modules are bundled either way, because a resumed session that has the files
# already just skips the download.
pilot:
	$(PY) scripts/kaggle_run.py pilot_train --gpu \
	  --kernel-source $(SECRET_KERNEL) \
	  --bundle kislap/config.py,kislap/model/reference.py,kislap/train/model_torch.py,kislap/train/pretrain.py,kislap/train/kv_cache.py,kislap/train/hf_hub.py,kislap/train/hf_corpus.py,kislap/train/ckpt_hub.py \
	  $(if $(CORPUS),--env KISLAP_CORPUS_REPO=$(CORPUS),) \
	  $(if $(CKPT),--env KISLAP_CKPT_REPO=$(CKPT),) \
	  $(if $(STEPS),--env KISLAP_STEPS=$(STEPS),) \
	  $(if $(MINUTES),--env KISLAP_MAX_MINUTES=$(MINUTES),) \
	  --timeout-min 540

tokenizers:
	@for f in bpe32k bpe48k bpe64k bpe48k_nopretok; do \
	  $(PY) scripts/hf_publish.py caasiyatnilab/kislap-tokenizers \
	    artifacts/kaggle-kislap-tokenizer-bakeoff/output/$$f.json \
	    --path-in-repo $$f.json --public; \
	done

# The TPU pool is a *separate* quota from the GPU one (20 h/week vs 30), so
# this probe costs the GPU budget nothing. It answers one question — is XLA
# faster than the measured 2xT4 anchor (~13.7k tok/s)? — and the kernel prints
# the verdict itself. Do not port anything before this number exists.
tpu-probe:
	$(PY) scripts/kaggle_run.py tpu_probe --tpu \
	  --bundle kislap/config.py,kislap/train/model_torch.py \
	  --timeout-min 90

# One corpus slice. The build is split by source: JOB=i, COUNT=n. With no
# JOB/COUNT it is the historical single-kernel whole build.
#   make tokenize TOKENS=4000000000 COUNT=7 JOB=3
tokenize:
	$(PY) scripts/kaggle_run.py pilot_data \
	  --bundle kislap/data/corpus.py \
	  --env KISLAP_TARGET_TOKENS=$(or $(TOKENS),4000000000) \
	  $(if $(COUNT),--env KISLAP_JOB_COUNT=$(COUNT) --env KISLAP_JOB_INDEX=$(or $(JOB),0),) \
	  --timeout-min 720

kernels:
	@ls -1 kislap/train/kernels

clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
