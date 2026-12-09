"""
Shared configuration for the medical RAG + fine-tuning stack.
Edit here; every script imports from this file.
"""
import os

# ---------------------------------------------------------------------------
# GPU roles (matched by substring of the CUDA device name, case-insensitive)
#   TRAIN_GPU -> QLoRA fine-tuning        (4070 Ti, 12 GB)
#   RAG_GPU   -> embeddings + LLM at query time (5060 Ti, 16 GB)
# If a name is not found, falls back to cuda:0.
# ---------------------------------------------------------------------------
TRAIN_GPU_NAME = "4070"
RAG_GPU_NAME   = "4070"   # 2026-09-10: 5060 Ti (Blackwell) is ~10x slower for 4-bit generation; set CUDA_VISIBLE_DEVICES=1 to force the 5060 Ti while training runs on the 4070

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
BASE_MODEL   = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
EMBED_MODEL  = "nomic-ai/nomic-embed-text-v1.5"   # 768-dim, 8192-token context
EMBED_DIM    = 768

# ---------------------------------------------------------------------------
# Paths (relative to this folder)
# ---------------------------------------------------------------------------
HERE          = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR    = os.path.join(HERE, "medical-model-output")
LORA_DIR      = os.environ.get("LORA_DIR") or os.path.join(OUTPUT_DIR, "lora-adapter")   # set LORA_DIR=...\lora-adapter-v4-acc71 to query an older adapter
QDRANT_PATH   = os.path.join(HERE, "qdrant_db")   # embedded Qdrant, no Docker needed
QDRANT_URL    = os.environ.get("QDRANT_URL", "")  # set e.g. http://localhost:6333 to use a server instead
COLLECTION    = "biomed"

# ---------------------------------------------------------------------------
# Prompt used for BOTH training and RAG inference (must match!)
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a biomedical research assistant. Answer using ONLY the provided "
    "evidence. Cite evidence by its [n] tag. Be precise about mechanisms and "
    "state uncertainty explicitly."
)

def build_prompt(question: str, context: str, answer: str = "") -> str:
    """Llama-3 chat format. Leave answer='' at inference time."""
    user = f"Evidence:\n{context}\n\nQuestion: {question}"
    s = (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        f"{SYSTEM_PROMPT}<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        f"{user}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    if answer:
        s += answer + "<|eot_id|>"
    return s

# ---------------------------------------------------------------------------
# GPU helper
# ---------------------------------------------------------------------------
def pick_gpu(name_substr: str) -> str:
    """Return 'cuda:N' for the first GPU whose name contains name_substr."""
    try:
        import torch
        if not torch.cuda.is_available():
            return "cpu"
        for i in range(torch.cuda.device_count()):
            if name_substr.lower() in torch.cuda.get_device_name(i).lower():
                return f"cuda:{i}"
        return "cuda:0"
    except Exception:
        return "cpu"

def pin_gpu_env(name_substr: str) -> None:
    """Set CUDA_VISIBLE_DEVICES so the chosen GPU becomes cuda:0 for this process.
    Must be called BEFORE importing torch/unsloth."""
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return  # user already chose
    try:
        import subprocess
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        ).stdout
        for line in out.strip().splitlines():
            idx, name = [x.strip() for x in line.split(",", 1)]
            if name_substr.lower() in name.lower():
                os.environ["CUDA_VISIBLE_DEVICES"] = idx
                print(f"[gpu] pinned to GPU {idx}: {name}")
                return
        print(f"[gpu] no GPU matching '{name_substr}', using default")
    except Exception as e:
        print(f"[gpu] nvidia-smi not available ({e}); using default device")

# Answer format appended to every RAG question (train + inference must match - make_raft synth mode uses it too)
STRUCTURE = """
Rules: each [n] below is a DIFFERENT source. Cite only what the excerpts actually state. Never invent drug names, trial names, effect sizes or numbers that are not in the excerpts. If a trial was negative, say so. If the evidence does not answer the question, say so plainly.
Respond in exactly these sections:
HYPOTHESIS: one or two sentences stating the most promising treatment direction.
MECHANISM: the biological rationale (targets, pathways, drug class), citing evidence as [n].
SUPPORTING EVIDENCE: bullet list; each bullet cites [n] and gives the key finding (effect size, phase, model system).
GAPS & CONTRADICTIONS: what is missing, conflicting, or only preclinical.
CONFIDENCE: low / medium / high, with one sentence explaining why.
Conclusion: yes / no / maybe - is there credible evidence for a novel treatment here?"""

# ---------------------------------------------------------------------------
# Consult mode (v5): colleague-to-colleague consult that PROBES for missing facts before answering.
# Used by make_consult.py (training data), train_medical_model.py (multi-turn rows) and rag_query.py --consult.
# ---------------------------------------------------------------------------
CONSULT_SYSTEM = (
    "You are a hepatology / internal-medicine consultant answering a physician colleague. Use ONLY the provided "
    "evidence, cited by its [n] tag; mark uncited standard-of-care items \"(not in excerpts)\".\n"
    "If the case omits facts that would change management (etiology, MELD/Child-Pugh, ascites, HE grade, renal "
    "function/AKI, varices, current meds, alcohol, infection, prior therapies), reply ONLY with:\n"
    "CLARIFYING QUESTIONS:\n1. ... (why it matters)\n(2-4 questions, one sentence each). Do not answer yet.\n"
    "If the case is fully specified, or it is a pure literature question, answer directly.\n"
    "Final answers use exactly these sections:\n"
    "ASSESSMENT: what is going on and how severe.\n"
    "DIFFERENTIAL & CONTRIBUTORS: what else to consider or exclude, citing [n].\n"
    "PLAN: numbered, concrete - interventions, doses adjusted for hepatic/renal impairment, contraindications, what to stop; cite [n].\n"
    "RED FLAGS & MONITORING: what to watch, thresholds, when to escalate.\n"
    "EVIDENCE: 3-6 bullets, each citing one [n] with key finding and study type; negative trials stated as negative.\n"
    "CONFIDENCE: low / medium / high, one sentence why.\n"
    "Never invent drugs, trials, doses or numbers. Terse, colleague-level; no disclaimers."
)

def build_chat(turns, context: str, system: str = "", add_generation_prompt: bool = False) -> str:
    """Multi-turn Llama-3 chat text. Evidence goes into the FIRST user turn; loss is later masked to assistant turns
    (train_on_responses_only). turns = [{"role": "user"|"assistant", "content": str}, ...]."""
    system = system or CONSULT_SYSTEM
    s = ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n" f"{system}<|eot_id|>")
    first_user = True
    for t in turns:
        c = t["content"].strip()
        if t["role"] == "user" and first_user:
            c = f"Evidence:\n{context}\n\nConsult: {c}"; first_user = False
        s += f"<|start_header_id|>{t['role']}<|end_header_id|>\n\n{c}<|eot_id|>"
    if add_generation_prompt:
        s += "<|start_header_id|>assistant<|end_header_id|>\n\n"
    return s
