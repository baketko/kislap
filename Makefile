# Kislap — developer entry points.
# On-device Python is stdlib-only; GPU work runs on Kaggle via scripts/kaggle_run.py.

PY ?= python3

.PHONY: help check test lint smoke selftest selftest-cpu tokenizers kernels clean

help:
	@echo "make check        # compileall + pyflakes + unit tests + smoke (the gate)"
	@echo "make test         # unit tests only"
	@echo "make lint         # pyflakes only"
	@echo "make selftest-cpu # FREE: validate the selftest suite on Kaggle CPU (no GPU quota)"
	@echo "make selftest     # push the GPU self-test kernel (ONLY after selftest-cpu is green)"
	@echo "make tokenizers   # publish tokenizer JSONs to HF (needs vault creds)"
	@echo "make kernels      # list kernel folders"

check:
	bash scripts/check.sh

test:
	$(PY) -m unittest discover -s tests -v

lint:
	$(PY) -m pyflakes kislap tests scripts

smoke:
	$(PY) scripts/smoke.py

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

tokenizers:
	@for f in bpe32k bpe48k bpe64k bpe48k_nopretok; do \
	  $(PY) scripts/hf_publish.py caasiyatnilab/kislap-tokenizers \
	    artifacts/kaggle-kislap-tokenizer-bakeoff/output/$$f.json \
	    --path-in-repo $$f.json --public; \
	done

kernels:
	@ls -1 kislap/train/kernels

clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
