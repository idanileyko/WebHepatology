"""
Consult eval - does the adapter probe like a consultant, and is the plan grounded?
=================================================================================
Runs the model on held-out consult dialogues (data/consult_eval.jsonl, made with a different --seed), using the
stored evidence block (no Qdrant needed), then scores with Kimi as judge against the reference dialogue.

Metrics
  probe_acc   : asked questions when the reference probed, answered directly when the reference was direct
  q_quality   : judge 0-5 - were the questions the ones that change management? (probe cases only)
  plan_quality: judge 0-5 - assessment/plan agrees with the reference and the evidence, no invented facts
  cites>=3    : final answer cites >= 3 distinct [n]
  unsupported : numbers / drug names in the answer that are not in the evidence (lower is better)

Usage:
    python eval_consult.py                     # adapter in medical-model-output/lora-adapter
    python eval_consult.py --no-lora           # base model for comparison
    python eval_consult.py --n 50 --judge none # skip Kimi, just probe_acc / cites / unsupported
"""
import argparse, json, os, re, sys, statistics
import config
config.pin_gpu_env(config.RAG_GPU_NAME)

PROBE_RE = re.compile(r"^[\s*#_]*CLARIFYING QUESTIONS", re.I)

JUDGE_Q = """You are grading a hepatology consultant model. A colleague presented this case:
{case}

A senior consultant (reference) asked these clarifying questions:
{ref}

The model asked:
{model}

Score 0-5: 5 = the model's questions capture the same management-changing facts as the reference (order and wording may differ);
3 = partially overlapping; 0 = irrelevant or generic. Return ONLY JSON: {{"score": n, "why": "..."}}"""

JUDGE_A = """You are grading a hepatology consultant model. Evidence excerpts available to both:
{evidence}

Case and the colleague's answers:
{case}

Reference assessment/plan (written by a senior consultant from the same excerpts):
{ref}

Model assessment/plan:
{model}

Score 0-5: 5 = same key conclusions and plan items, every clinical claim traceable to the excerpts, correct handling of
negative trials; subtract for invented drugs/trials/numbers, contradictions with the excerpts, missed red flags, or
missing sections. Return ONLY JSON: {{"score": n, "why": "..."}}"""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(config.HERE, "data", "consult_eval.jsonl"))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--no-lora", dest="no_lora", action="store_true")
    ap.add_argument("--judge", default="kimi", help="kimi | openai | deepseek | lmstudio | none")
    ap.add_argument("--judge_only", action="store_true", help="re-judge saved outputs (runs/consult_outputs_<model>.jsonl), no GPU")
    ap.add_argument("--max_new_tokens", type=int, default=700)
    a = ap.parse_args()
    import rag_query
    from rag_query import generate, unsupported_claims
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")][: a.n]
    lp = config.LORA_DIR.rstrip("\\/")
    model_name = "base" if a.no_lora else (os.path.basename(lp) if os.path.basename(lp) != "lora-adapter"
                                            else {"medical-model-output": "v5"}.get(os.path.basename(os.path.dirname(lp)),
                                                                                    os.path.basename(os.path.dirname(lp)).replace("medical-model-output-", "")))
    os.makedirs(os.path.join(config.HERE, "runs"), exist_ok=True)
    out_path = os.path.join(config.HERE, "runs", f"consult_outputs_{model_name}.jsonl")
    print(f"[eval] {len(rows)} held-out consults from {a.data} | model={model_name}")

    # ---- pass 1: generate (GPU) ----
    if a.judge_only and os.path.exists(out_path):
        outs = [json.loads(l) for l in open(out_path, encoding="utf-8")][: len(rows)]
        rows = rows[: len(outs)]
        print(f"[eval] judge-only: {len(outs)} saved outputs")
    else:
        model, tok = rag_query.load_llm(use_lora=not a.no_lora, force_lora=True)
        outs = []
        if os.path.exists(out_path):                      # resume: keep finished cases
            outs = [json.loads(l) for l in open(out_path, encoding="utf-8")]
            outs = [o for o in outs if o.get("i")]
            print(f"[eval] resuming: {len(outs)} cases already generated")
        with open(out_path, "a", encoding="utf-8") as f:
            for i, r in enumerate(rows, 1):
                if i <= len(outs):
                    continue
                turns = [r["turns"][0]]; ctx = r["context"]
                first, _ = generate(model, tok, config.build_chat(turns, ctx, add_generation_prompt=True), a.max_new_tokens, 0.0, stream=False)
                probed = bool(PROBE_RE.match(first)); final = first
                if probed:
                    reply = r["turns"][2]["content"] if r["kind"] == "probe" else "All the details are in the case as given."
                    turns += [{"role": "assistant", "content": first}, {"role": "user", "content": reply}]
                    final, _ = generate(model, tok, config.build_chat(turns, ctx, add_generation_prompt=True), a.max_new_tokens, 0.0, stream=False)
                rec = {"i": i, "kind": r["kind"], "probed": probed, "first": first, "final": final,
                       "case_full": "\n".join(t["content"] for t in turns if t["role"] == "user")}
                outs.append(rec); f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
                if i <= 2:
                    print(f"\n--- sample {i} ({r['kind']}) ---\n{r['turns'][0]['content'][:300]}\n>>> {final[:600]}\n")
                print(f"[gen] {i}/{len(rows)} probed={sum(o['probed'] for o in outs)}", end="\r")
        print()
        del model

    # ---- cheap metrics ----
    probe_ok = sum(o["probed"] == (r["kind"] == "probe") for o, r in zip(outs, rows))
    cites3 = sum(len(set(re.findall(r"\[(\d+)\]", o["final"]))) >= 3 for o in outs)
    unsup = [sum(len(x) for x in unsupported_claims(o["final"], r["context"] + "\n" + o["case_full"])) for o, r in zip(outs, rows)]

    # ---- pass 2: judge (parallel API calls) ----
    qs, ps = [], []
    if a.judge != "none":
        import make_raft
        gen = make_raft.OpenAIGen(a.judge)
        q_items = [(o, r) for o, r in zip(outs, rows) if o["probed"] and r["kind"] == "probe"]
        q_prompts = [JUDGE_Q.format(case=r["turns"][0]["content"], ref=r["turns"][1]["content"], model=o["first"]) for o, r in q_items]
        p_prompts = [JUDGE_A.format(evidence=r["context"][:6000], case=o["case_full"], ref=r["turns"][-1]["content"], model=o["final"]) for o, r in zip(outs, rows)]
        print(f"[judge] {len(q_prompts)} question prompts + {len(p_prompts)} plan prompts via {a.judge} ({gen.workers} parallel) ...")
        def score(out):
            m = re.search(r"\{.*\}", out or "", re.S)
            try: return int(json.loads(m.group(0), strict=False)["score"])
            except Exception: return None
        qs = [s for s in map(score, gen(q_prompts)) if s is not None]
        ps = [s for s in map(score, gen(p_prompts)) if s is not None]

    res = {"n": len(rows), "model": model_name, "probe_acc": probe_ok / len(rows),
           "probed_share": sum(o["probed"] for o in outs) / len(rows), "q_quality": statistics.mean(qs) if qs else None,
           "plan_quality": statistics.mean(ps) if ps else None, "cites3": cites3 / len(rows),
           "unsupported_mean": statistics.mean(unsup), "judge": a.judge, "n_judged_q": len(qs), "n_judged_plan": len(ps)}
    print("\n[eval] " + json.dumps(res, indent=2))
    fn = os.path.join(config.HERE, "runs", f"consult_eval_{model_name}.json")
    json.dump(res, open(fn, "w"), indent=2); print(f"[saved] {fn}")

if __name__ == "__main__":
    main()
