"""
Medical QLoRA Fine-Tuning (Unsloth)  -  evidence-grounded Q&A
=============================================================
Trains Llama-3.1-8B-Instruct (4-bit) to answer biomedical questions FROM
PROVIDED EVIDENCE, using PubMedQA (context + question -> reasoned answer +
yes/no/maybe conclusion). Same prompt format as rag_query.py, so the model
learns exactly the job it will do at RAG time.

Runs on the 4070 Ti (12 GB) with the defaults below (~9-10 GB peak).

Usage:
    python train_medical_model.py                      # full run: 10k artificial + 900 expert, 2 epochs (~2.7 h on 4070 Ti)
    python train_medical_model.py --max_samples 300 --epochs 1   # smoke test (~6 min)
    python train_medical_model.py --artificial 25000 --epochs 2  # bigger (~6.5 h)
    python train_medical_model.py --dataset medalpaca/medical_meadow_medqa  # any HF instruction set
"""
import argparse, inspect, json, os, re, sys, random
from datetime import datetime

import config
config.pin_gpu_env(config.TRAIN_GPU_NAME)   # BEFORE torch import

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", default=config.BASE_MODEL)
    p.add_argument("--dataset", default="pubmedqa",
                   help="comma-separated: 'pubmedqa', a local .jsonl with question/context/answer (e.g. data/raft.jsonl), "
                        "or an HF instruction dataset id. e.g. --dataset pubmedqa,data/raft.jsonl")
    p.add_argument("--artificial", type=int, default=10000,
                   help="pubmedqa: how many pqa_artificial samples to add to the 1k expert-labeled set")
    p.add_argument("--max_samples", type=int, default=0, help="cap total train samples (0 = all)")
    p.add_argument("--output_dir", default=config.OUTPUT_DIR)
    p.add_argument("--max_seq_length", type=int, default=2048)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--eval_n", type=int, default=100, help="held-out expert-labeled samples for accuracy")
    p.add_argument("--save_merged", action="store_true")
    p.add_argument("--push_to_hub", default="")
    p.add_argument("--resume", action="store_true", help="resume from last checkpoint in output_dir")
    p.add_argument("--responses_only", action="store_true",
                   help="compute loss only on assistant turns (required for multi-turn consult data; fine for single-turn too)")
    return p.parse_args()

# ---------------------------------------------------------------------------
def check_env():
    import torch
    print("=" * 64); print("MEDICAL QLoRA TRAINER"); print("=" * 64)
    print(f"torch {torch.__version__} | cuda {torch.version.cuda} | available {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("No CUDA GPU visible - aborting (set CUDA_VISIBLE_DEVICES or check drivers)."); sys.exit(1)
    for i in range(torch.cuda.device_count()):
        pr = torch.cuda.get_device_properties(i)
        print(f"  cuda:{i} {pr.name} {pr.total_memory/1024**3:.1f} GB  sm_{pr.major}{pr.minor}")
    print()

def load_model(a):
    from unsloth import FastLanguageModel
    print(f"[model] {a.base_model}  seq={a.max_seq_length}")
    model, tok = FastLanguageModel.from_pretrained(
        model_name=a.base_model, max_seq_length=a.max_seq_length, dtype=None, load_in_4bit=True)
    model = FastLanguageModel.get_peft_model(
        model, r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none", use_gradient_checkpointing="unsloth", random_state=42)
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    tot = sum(p.numel() for p in model.parameters())
    print(f"[model] trainable {tr:,} / {tot:,} ({100*tr/tot:.2f}%)\n")
    return model, tok

# ---------------------------------------------------------------------------
def pubmedqa_context(ctx) -> str:
    parts = ctx.get("contexts") or []
    labels = ctx.get("labels") or [""] * len(parts)
    return "\n".join(f"[{i+1}] ({lab}) {txt}" if lab else f"[{i+1}] {txt}"
                     for i, (txt, lab) in enumerate(zip(parts, labels)))

def pubmedqa_answer(long_answer: str, decision: str) -> str:
    return f"{long_answer.strip()}\n\nConclusion: {decision.strip().lower()}."

def build_pubmedqa(a, tok):
    from datasets import load_dataset, concatenate_datasets
    print("[data] PubMedQA pqa_labeled (1k expert) ...")
    lab = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train").shuffle(seed=42)
    eval_raw = lab.select(range(a.eval_n))
    lab_train = lab.select(range(a.eval_n, len(lab)))
    parts = [lab_train]
    if a.artificial > 0:
        print(f"[data] PubMedQA pqa_artificial (sampling {a.artificial}) ...")
        art = load_dataset("qiaojin/PubMedQA", "pqa_artificial", split="train").shuffle(seed=42)
        parts.append(art.select(range(min(a.artificial, len(art)))))
    train_raw = concatenate_datasets(parts).shuffle(seed=42)
    if a.max_samples:
        train_raw = train_raw.select(range(min(a.max_samples, len(train_raw))))

    def fmt(batch):
        return {"text": [config.build_prompt(q, pubmedqa_context(c), pubmedqa_answer(la, fd))
                         for q, c, la, fd in zip(batch["question"], batch["context"],
                                                 batch["long_answer"], batch["final_decision"])]}
    train = train_raw.map(fmt, batched=True, remove_columns=train_raw.column_names)
    ev = eval_raw.map(fmt, batched=True, remove_columns=[c for c in eval_raw.column_names
                                                        if c not in ("question", "context", "final_decision")])
    return train, ev

def build_jsonl(path, a, tok):
    """Local file. Rows are either RAFT-style {question, context, answer} (single turn, Conclusion: x at the end)
    or consult-style {context, turns:[{role,content}...]} (multi-turn, from make_consult.py).
    'path*2' repeats the file twice (up-weighting)."""
    from datasets import load_dataset, concatenate_datasets
    repeat = 1
    if "*" in path:
        path, r = path.rsplit("*", 1); repeat = max(1, int(r))
    ds = load_dataset("json", data_files=path, split="train").shuffle(seed=42)
    if a.max_samples:
        ds = ds.select(range(min(ds.num_rows, a.max_samples)))
    cols = ds.column_names
    if "turns" in cols:
        def fmt(b):
            return {"text": [config.build_chat(t, c) for t, c in zip(b["turns"], b["context"])]}
        if not a.responses_only:
            print("[data] WARNING: multi-turn data without --responses_only: the model will also learn to write the colleague's turns")
    else:
        def fmt(b):
            return {"text": [config.build_prompt(q, c, ans) for q, c, ans in zip(b["question"], b["context"], b["answer"])]}
    out = ds.map(fmt, batched=True, remove_columns=cols).select_columns(["text"])
    if repeat > 1:
        out = concatenate_datasets([out] * repeat)
    print(f"[data] {path}: {ds.num_rows:,} rows x{repeat} = {len(out):,} samples")
    return out

def build_generic(a, tok):
    """Any HF instruction/QA dataset - no evidence context."""
    from datasets import load_dataset
    ds = load_dataset(a.dataset, split="train").shuffle(seed=42)
    if a.max_samples:
        ds = ds.select(range(min(a.max_samples, len(ds))))
    cols = ds.column_names
    def pick(ex, i):
        if "input" in cols and "output" in cols and "instruction" in cols:
            q = ex["instruction"][i] + ("\n" + ex["input"][i] if ex["input"][i] else "")
            return q, ex["output"][i]
        for qc, ac in [("input", "output"), ("question", "answer"), ("Patient", "Doctor")]:
            if qc in cols and ac in cols:
                return ex[qc][i], ex[ac][i]
        return str(ex[cols[0]][i]), str(ex[cols[1]][i])
    def fmt(b):
        n = len(b[cols[0]]); out = []
        for i in range(n):
            q, ans = pick(b, i)
            out.append(config.build_prompt(q, "(none provided)", ans))
        return {"text": out}
    ds = ds.map(fmt, batched=True, remove_columns=cols)
    sp = ds.train_test_split(test_size=min(0.05, 500 / len(ds)), seed=42)
    return sp["train"], sp["test"]

# ---------------------------------------------------------------------------
def _filter_kwargs(cls, kw):
    sig = inspect.signature(cls.__init__).parameters
    return {k: v for k, v in kw.items() if k in sig}

def train(model, tok, train_ds, eval_ds, a):
    import torch
    from trl import SFTConfig, SFTTrainer
    bf16 = torch.cuda.is_bf16_supported()
    print(f"[train] samples={len(train_ds):,} epochs={a.epochs} batch={a.batch_size}x{a.grad_accum} "
          f"lr={a.lr} {'bf16' if bf16 else 'fp16'}")
    cfg_kw = dict(
        output_dir=a.output_dir, num_train_epochs=a.epochs,
        per_device_train_batch_size=a.batch_size, per_device_eval_batch_size=a.batch_size,
        gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr,
        lr_scheduler_type="cosine", warmup_ratio=0.03, weight_decay=0.01,
        bf16=bf16, fp16=not bf16, logging_steps=10,
        eval_strategy="steps", evaluation_strategy="steps", eval_steps=200, save_strategy="steps", save_steps=200, save_total_limit=2,
        optim="adamw_8bit", seed=42, report_to="none",
        dataset_text_field="text", max_length=a.max_seq_length, max_seq_length=a.max_seq_length,
        packing=False, dataset_num_proc=2,
    )
    cfg = SFTConfig(**_filter_kwargs(SFTConfig, cfg_kw))
    tr_kw = dict(model=model, args=cfg, train_dataset=train_ds,
                 eval_dataset=eval_ds.select_columns(["text"]),
                 tokenizer=tok, processing_class=tok)
    trainer = SFTTrainer(**_filter_kwargs(SFTTrainer, tr_kw))
    if a.responses_only:
        from unsloth.chat_templates import train_on_responses_only
        trainer = train_on_responses_only(trainer, instruction_part="<|start_header_id|>user<|end_header_id|>\n\n",
                                          response_part="<|start_header_id|>assistant<|end_header_id|>\n\n")
        print("[train] loss masked to assistant turns only")
    stats = trainer.train(resume_from_checkpoint=a.resume or None)
    print(f"\n[train] done  steps={stats.global_step} loss={stats.training_loss:.4f} "
          f"time={stats.metrics['train_runtime']/60:.1f} min\n")
    return trainer

# ---------------------------------------------------------------------------
def evaluate(model, tok, eval_ds, a):
    from unsloth import FastLanguageModel
    import torch
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()   # silence the max_length/max_new_tokens notice on every generate()
    FastLanguageModel.for_inference(model)
    if "final_decision" not in eval_ds.column_names:
        print("[eval] generic dataset - skipping decision accuracy"); return {}
    correct, n = 0, 0
    print(f"[eval] yes/no/maybe accuracy on {len(eval_ds)} held-out expert-labeled questions ...")
    for ex in eval_ds:
        prompt = config.build_prompt(ex["question"], pubmedqa_context(ex["context"]))
        ids = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=220, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        txt = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        m = re.search(r"conclusion:\s*(yes|no|maybe)", txt, re.I)
        pred = m.group(1).lower() if m else "?"
        correct += pred == ex["final_decision"].lower(); n += 1
        if n <= 2:
            print(f"\n  Q: {ex['question']}\n  A: {txt[:400]}\n  gold={ex['final_decision']} pred={pred}")
    acc = correct / max(n, 1)
    print(f"\n[eval] decision accuracy: {acc:.1%}  ({correct}/{n})   "
          f"(paper baselines: ~55% majority, ~78% GPT-4 zero-shot)\n")
    return {"decision_accuracy": acc, "n": n}

# ---------------------------------------------------------------------------
def save(model, tok, a, metrics):
    lora_dir = os.path.join(a.output_dir, "lora-adapter")     # follows --output_dir so a v6 run never overwrites the live adapter
    os.makedirs(lora_dir, exist_ok=True)
    model.save_pretrained(lora_dir); tok.save_pretrained(lora_dir)
    print(f"[save] LoRA adapter -> {lora_dir}")
    if a.save_merged:
        md = os.path.join(a.output_dir, "merged-model")
        model.save_pretrained_merged(md, tok, save_method="merged_16bit")
        print(f"[save] merged 16-bit model -> {md}")
    if a.push_to_hub:
        model.push_to_hub(a.push_to_hub, tok, save_method="lora"); print(f"[save] pushed {a.push_to_hub}")
    meta = {**vars(a), **metrics, "timestamp": datetime.now().isoformat()}
    json.dump(meta, open(os.path.join(a.output_dir, "training_config.json"), "w"), indent=2)

def main():
    a = parse_args()
    check_env()
    model, tok = load_model(a)
    from datasets import concatenate_datasets
    parts, eval_ds = [], None
    for name in [x.strip() for x in a.dataset.split(",") if x.strip()]:
        if name == "pubmedqa":
            tr, ev = build_pubmedqa(a, tok); parts.append(tr); eval_ds = eval_ds or ev
        elif ".jsonl" in name or name.endswith(".json"):
            parts.append(build_jsonl(name, a, tok))
        else:
            tr, ev = build_generic(a, tok); parts.append(tr); eval_ds = eval_ds or ev
    train_ds = concatenate_datasets([p.select_columns(["text"]) for p in parts]).shuffle(seed=42) if len(parts) > 1 else parts[0]
    if eval_ds is None:   # jsonl-only run: hold out 3% for eval loss
        sp = train_ds.train_test_split(test_size=0.03, seed=42); train_ds, eval_ds = sp["train"], sp["test"]
    print(f"[data] total train samples: {len(train_ds):,}")
    print("[data] sample:\n" + "-" * 40 + "\n" + train_ds[0]["text"][:700] + "\n" + "-" * 40 + "\n")
    train(model, tok, train_ds, eval_ds, a)
    metrics = evaluate(model, tok, eval_ds, a)
    save(model, tok, a, metrics)
    print("=" * 64 + "\nDONE.  Next:  python rag_query.py --question \"...\"\n" + "=" * 64)

if __name__ == "__main__":
    main()
