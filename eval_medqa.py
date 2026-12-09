"""
Knowledge eval - USMLE-style multiple choice, closed-book (and optional RAG on the liver slice)
==============================================================================================
Scores the base model and/or the current adapter on public MCQ benchmarks with published human anchors:

  MedQA (USMLE, 4 options, 1,273 test Qs)   human: USMLE pass ~60%, expert clinicians ~87%
  MMLU clinical_knowledge / professional_medicine / college_medicine / anatomy / medical_genetics (945 Qs)
                                              human: expert ~90% (MMLU paper, averaged)
  MedMCQA validation (random 500 of 4,183)   no official human anchor
  LIVER slice: every question above that mentions cirrhosis/hepat*/liver/ascites/HE/varices/portal HTN/jaundice/bilirubin
               - scored closed-book, and with --rag also with 6 retrieved corpus chunks prepended

Scoring = log-likelihood of the answer letter (one forward pass per question, no sampling, no parsing), zero-shot.

Usage:
    python eval_medqa.py                 # adapter in LORA_DIR (default medical-model-output/lora-adapter)
    python eval_medqa.py --no-lora       # base Llama-3.1-8B-Instruct
    python eval_medqa.py --rag           # also run the liver slice with retrieval (needs Qdrant free)
    python eval_medqa.py --n 200         # quick smoke: cap each dataset at 200
Output: runs/medqa_eval_<model>.json + a printed table.
"""
import argparse, json, os, re, random, statistics, sys, time
import config
config.pin_gpu_env(config.RAG_GPU_NAME)

LIVER = re.compile(r"cirrho|hepat|\bliver\b|ascites|encephalopath|varice|portal hypertension|jaundice|bilirubin|"
                   r"cholestat|steato|nash\b|mash\b|hepatorenal|paracentesis|lactulose|rifaximin|child-pugh|meld\b", re.I)

def load_sets(cap, seed):
    from datasets import load_dataset
    rng = random.Random(seed)
    out = {}
    ds = load_dataset("GBaker/MedQA-USMLE-4-options", split="test")
    out["medqa"] = [{"q": r["question"], "opts": [r["options"][k] for k in "ABCD"], "ans": "ABCD".index(r["answer_idx"])} for r in ds]
    mm = []
    for sub in ["clinical_knowledge", "professional_medicine", "college_medicine", "anatomy", "medical_genetics"]:
        d = load_dataset("cais/mmlu", sub, split="test")
        mm += [{"q": r["question"], "opts": list(r["choices"]), "ans": int(r["answer"]), "sub": sub} for r in d]
    out["mmlu_med"] = mm
    d = load_dataset("openlifescienceai/medmcqa", split="validation")
    rows = [{"q": r["question"], "opts": [r["opa"], r["opb"], r["opc"], r["opd"]], "ans": int(r["cop"])} for r in d
            if all(r[k] for k in ("opa", "opb", "opc", "opd")) and r["cop"] in (0, 1, 2, 3)]
    liver_mc = [r for r in rows if LIVER.search(r["q"] + " " + " ".join(r["opts"]))]
    rng.shuffle(rows)
    out["medmcqa"] = rows[:500]
    # liver slice = liver questions from all three sources (MedMCQA liver questions beyond the random 500 are included)
    liver = [r for name in ("medqa", "mmlu_med") for r in out[name] if LIVER.search(r["q"] + " " + " ".join(r["opts"]))] + liver_mc
    out["liver"] = liver
    if cap:
        for k in out:
            out[k] = out[k][:cap]
    return out

def fmt(q, opts, evidence=None):
    letters = "ABCD"
    body = q.strip() + "\n" + "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(opts)) + "\nAnswer with only the letter."
    if evidence:
        body = "Evidence:\n" + evidence + "\n\n" + body
    return body

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-lora", dest="no_lora", action="store_true")
    ap.add_argument("--rag", action="store_true", help="also score the liver slice with retrieved evidence")
    ap.add_argument("--n", type=int, default=0, help="cap each dataset (smoke test)")
    ap.add_argument("--top_k", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    import torch
    import rag_query
    model, tok = rag_query.load_llm(use_lora=not a.no_lora, force_lora=True, max_seq_length=4096)
    lp = config.LORA_DIR.rstrip("\\/")
    name = "base" if a.no_lora else (os.path.basename(lp) if os.path.basename(lp) != "lora-adapter"
                                     else {"medical-model-output": "v6-live"}.get(os.path.basename(os.path.dirname(lp)),
                                                                                  os.path.basename(os.path.dirname(lp)).replace("medical-model-output-", "")))
    print(f"[eval] model={name}")
    sets = load_sets(a.n, a.seed)
    for k, v in sets.items():
        print(f"[data] {k}: {len(v)}")
    # candidate token ids for each letter (with and without leading space)
    cand = []
    for L in "ABCD":
        ids = {tok.encode(L, add_special_tokens=False)[-1], tok.encode(" " + L, add_special_tokens=False)[-1]}
        cand.append(sorted(ids))

    @torch.no_grad()
    def pick(prompt):
        msgs = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt", truncation=True, max_length=4000).to(model.device)
        logits = model(**ids).logits[0, -1].float()
        scores = [max(logits[i].item() for i in c) for c in cand]
        return max(range(4), key=lambda i: scores[i])

    results = {"model": name, "n_cap": a.n}
    for k in ("medqa", "mmlu_med", "medmcqa", "liver"):
        rows = sets[k]; hit = 0; t0 = time.time(); by_sub = {}
        for i, r in enumerate(rows, 1):
            ok = pick(fmt(r["q"], r["opts"])) == r["ans"]; hit += ok
            if "sub" in r:
                by_sub.setdefault(r["sub"], [0, 0]); by_sub[r["sub"]][0] += ok; by_sub[r["sub"]][1] += 1
            if i % 50 == 0:
                print(f"[{k}] {i}/{len(rows)} acc={hit/i:.1%} ({(time.time()-t0)/i:.2f}s/q)", end="\r")
        results[k] = {"n": len(rows), "acc": hit / max(1, len(rows))}
        if by_sub:
            results[k]["by_subject"] = {s: v[0] / v[1] for s, v in by_sub.items()}
        print(f"\n[{k}] acc={hit/max(1,len(rows)):.1%}  n={len(rows)}  ({time.time()-t0:.0f}s)")

    if a.rag:
        import ingest
        client = ingest.get_qdrant(); emb = ingest.get_embedder(config.pick_gpu(config.RAG_GPU_NAME))
        rows = sets["liver"]; hit = 0; t0 = time.time()
        for i, r in enumerate(rows, 1):
            hits = rag_query.retrieve(client, emb, r["q"], top_k=a.top_k, device=config.pick_gpu(config.RAG_GPU_NAME))
            ev = rag_query.format_evidence(hits, max_words=180) if hits else None
            hit += pick(fmt(r["q"], r["opts"], ev)) == r["ans"]
            if i % 20 == 0:
                print(f"[liver+rag] {i}/{len(rows)} acc={hit/i:.1%}", end="\r")
        results["liver_rag"] = {"n": len(rows), "acc": hit / max(1, len(rows)), "top_k": a.top_k}
        print(f"\n[liver+rag] acc={hit/max(1,len(rows)):.1%}  n={len(rows)}  ({time.time()-t0:.0f}s)")
        client.close()

    results["human_anchors"] = {"medqa_usmle_pass": 0.60, "medqa_expert_clinician": 0.87, "mmlu_expert_avg": 0.90}
    os.makedirs(os.path.join(config.HERE, "runs"), exist_ok=True)
    fn = os.path.join(config.HERE, "runs", f"medqa_eval_{name}.json")
    json.dump(results, open(fn, "w"), indent=2)
    print("\n[eval] " + json.dumps({k: (round(v["acc"], 3) if isinstance(v, dict) and "acc" in v else v)
                                    for k, v in results.items() if k != "human_anchors"}))
    print(f"[saved] {fn}")

if __name__ == "__main__":
    main()