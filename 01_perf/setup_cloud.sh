#!/usr/bin/env bash
# Everything after the clone on a rented GPU (RunPod "PyTorch" template). ~2 min.
# Needs torch >= 2.4 (fused AdamW, flash SDPA, torch.compile all work there). On the pod's terminal:
#   export GH_TOKEN=<fine-grained read-only token> GH_USER=<your github username>
#   cd /workspace && git clone https://$GH_TOKEN@github.com/$GH_USER/mlsys-month.git && cd mlsys-month
#   bash 01_perf/setup_cloud.sh
# Then: B=16 T=1024 STEPS=50 TAG="A100" PREFIX=a100 OUT=/workspace/a100_ladder.tgz bash 01_perf/run_ladder.sh
set -euo pipefail
[ -f mlsys/gpt.py ] || { echo "run me from mlsys-month/"; exit 1; }

echo "== 1. GPU + torch (don't upgrade torch on the pod unless it is older than 2.4)"
nvidia-smi --query-gpu=name,memory.total,clocks.max.sm,driver_version --format=csv
python - <<'PY'
import torch
ok = torch.cuda.is_available()
cap = torch.cuda.get_device_capability() if ok else None
print("torch", torch.__version__, "| cuda", torch.version.cuda, "|", torch.cuda.get_device_name() if ok else "NO GPU",
      "| sm", cap, "| native bf16 (sm80+):", bool(cap and cap >= (8, 0)))
major, minor = (int(x) for x in torch.__version__.split(".")[:2])
assert ok, "no CUDA GPU visible"
assert (major, minor) >= (2, 4), "torch is older than 2.4: pick a newer template"
if (major, minor) < (2, 5): print("note: torch 2.4 works for this ladder, but newer is faster; do not upgrade on the pod")
PY

echo "== 2. install the repo (NOT -r requirements.txt: its torch pin would reinstall torch)"
pip install -q -e . tiktoken pytest

echo "== 3. data (tinyshakespeare, ~1 MB; throughput doesn't depend on the text)"
mkdir -p data
[ -f data/input.txt ] || wget -q -O data/input.txt \
    https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
python -c "from mlsys.data import DataLoaderLite; DataLoaderLite(16, 1024, 'train')"

echo "== 4. fast tests (no HF download)"
pytest -q tests/test_perf.py tests/test_gpt_init.py tests/test_attn_sdpa.py tests/test_train.py

git log --oneline -1
echo "== setup OK. Next: B=16 T=1024 STEPS=50 TAG=\"A100\" PREFIX=a100 OUT=/workspace/a100_ladder.tgz bash 01_perf/run_ladder.sh"
