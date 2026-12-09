"""Run first:  python check_env.py   - verifies GPUs, CUDA, and the key libraries."""
import importlib, subprocess, sys

def ver(name):
    try:
        m = importlib.import_module(name)
        return getattr(m, "__version__", "ok")
    except Exception as e:
        return f"MISSING ({e.__class__.__name__})"

print("python", sys.version.split()[0])
for lib in ["torch", "unsloth", "transformers", "trl", "peft", "bitsandbytes", "datasets",
            "sentence_transformers", "qdrant_client", "einops", "requests"]:
    print(f"  {lib:22s} {ver(lib)}")

try:
    import torch
    print(f"\nCUDA available: {torch.cuda.is_available()}   torch cuda build: {torch.version.cuda}")
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        note = ""
        if p.major >= 12:  # Blackwell (RTX 50xx)
            cu = tuple(int(x) for x in (torch.version.cuda or "0.0").split(".")[:2])
            if cu < (12, 8):
                note = "  <-- Blackwell needs a CUDA 12.8+ torch build (pip install torch --index-url https://download.pytorch.org/whl/cu128)"
        print(f"  cuda:{i} {p.name} {p.total_memory/1024**3:.1f} GB sm_{p.major}{p.minor}{note}")
    print("  bf16 supported:", torch.cuda.is_bf16_supported() if torch.cuda.is_available() else "n/a")
except Exception as e:
    print("torch check failed:", e)

try:
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,driver_version",
                          "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout
    print("\nnvidia-smi:\n" + out)
except Exception as e:
    print("nvidia-smi not found:", e)

import config
print(f"train GPU -> {config.pick_gpu(config.TRAIN_GPU_NAME)}   rag GPU -> {config.pick_gpu(config.RAG_GPU_NAME)}")
