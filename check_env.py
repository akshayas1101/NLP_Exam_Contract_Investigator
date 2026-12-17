"""Phase 0 check: GPU, PyTorch build, key packages and Ollama.

Run:  python check_env.py
"""
import importlib
import json
import sys
import urllib.request

ok = True


def report(name, good, detail=""):
    global ok
    ok = ok and good
    print(f"[{'OK ' if good else 'FAIL'}] {name}{(' - ' + detail) if detail else ''}")


print(f"Python {sys.version.split()[0]}")
report("Python >= 3.10", sys.version_info >= (3, 10))

# --- PyTorch + CUDA ---------------------------------------------------------
try:
    import torch

    report("torch import", True, torch.__version__)
    cuda = torch.cuda.is_available()
    report("CUDA available", cuda, "" if cuda else "install the cu128 wheel (see requirements.txt)")
    if cuda:
        name = torch.cuda.get_device_name(0)
        archs = torch.cuda.get_arch_list()
        report("GPU", True, name)
        report("Blackwell kernels (sm_120) in this build", "sm_120" in archs, ",".join(archs))
        try:
            x = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
            torch.cuda.synchronize()
            _ = (x @ x).sum().item()
            report("fp16 matmul on GPU", True)
        except Exception as e:  # noqa: BLE001
            report("fp16 matmul on GPU", False, repr(e))
        free, total = torch.cuda.mem_get_info()
        print(f"       VRAM free {free/2**30:.1f} GB of {total/2**30:.1f} GB")
except ImportError:
    report("torch import", False, "pip install torch --index-url https://download.pytorch.org/whl/cu128")

# --- Python packages --------------------------------------------------------
for pkg in ["transformers", "datasets", "sentence_transformers", "sklearn", "spacy",
            "faiss", "fitz", "bs4", "datasketch", "networkx", "streamlit", "yaml", "requests"]:
    try:
        m = importlib.import_module(pkg)
        report(f"import {pkg}", True, getattr(m, "__version__", ""))
    except ImportError as e:
        report(f"import {pkg}", False, str(e))

# --- Ollama -----------------------------------------------------------------
try:
    with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3) as r:
        models = [m["name"] for m in json.load(r).get("models", [])]
    report("Ollama running", True, ", ".join(models) or "no models pulled yet")
    report("qwen2.5:3b pulled", any(m.startswith("qwen2.5:3b") for m in models), "ollama pull qwen2.5:3b")
except Exception:  # noqa: BLE001
    report("Ollama running", False, "install from ollama.com and start it")

print("\nAll checks passed." if ok else "\nSome checks failed - fix those before Phase 1.")
