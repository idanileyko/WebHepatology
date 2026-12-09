"""
RAG query: question -> nomic embed -> Qdrant -> fine-tuned Llama -> structured hypothesis
=========================================================================================
Runs on the 5060 Ti (16 GB): embedder (~0.5 GB) + 4-bit LLM (~6 GB).

Usage:
    python rag_query.py --question "What novel treatments are being explored for glioblastoma?"
    python rag_query.py --question "..." --source pubmed --since 2020 --top_k 12
    python rag_query.py                          # interactive
    python rag_query.py --no-lora --question ... # base model, no fine-tune (for A/B comparison)
    python rag_query.py --retrieve-only --question ...   # just show what Qdrant returns

Output sections: HYPOTHESIS / MECHANISM / SUPPORTING EVIDENCE / GAPS & CONTRADICTIONS /
CONFIDENCE, followed by a numbered reference list for every [n] the model cited.
"""
import argparse, json, os, re, sys
from datetime import datetime

import config
config.pin_gpu_env(config.RAG_GPU_NAME)   # BEFORE torch import

import ingest  # reuse embedder + qdrant helpers

STRUCTURE = config.STRUCTURE

RERANKER = "BAAI/bge-reranker-v2-m3"
_reranker = None
def get_reranker(device):
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        print(f"[rerank] loading {RERANKER}")
        _reranker = CrossEncoder(RERANKER, device=device, max_length=1024)
    return _reranker

# ---------------------------------------------------------------------------
def retrieve(client, embedder, question, top_k=8, source=None, since=None, topic=None, per_doc=2,
             doc_type=None, cite_boost=0.005, rerank=True, device="cpu"):
    """cite_boost: adds cite_boost*log1p(cited_by) to the similarity score (OpenAlex records only)
    so heavily-cited works float up among near-equal matches. 0 disables."""
    import math
    from qdrant_client.models import Filter, FieldCondition, MatchValue, Range
    must = []
    if source:
        must.append(FieldCondition(key="source", match=MatchValue(value=source)))
    if doc_type:
        must.append(FieldCondition(key="type", match=MatchValue(value=doc_type)))
    if since:
        must.append(FieldCondition(key="year", range=Range(gte=since)))
    if topic:
        must.append(FieldCondition(key="topic", match=MatchValue(value=topic)))
    flt = Filter(must=must) if must else None
    vec = ingest.embed_query(embedder, question).tolist()
    limit = max(100, top_k * per_doc * 4) if rerank else top_k * per_doc * 2   # bigger candidate pool now that the DB is ~250k chunks
    if hasattr(client, "query_points"):
        hits = client.query_points(config.COLLECTION, query=vec, limit=limit, query_filter=flt,
                                   with_payload=True).points
    else:  # older qdrant-client
        hits = client.search(config.COLLECTION, query_vector=vec, limit=limit, query_filter=flt)
    # drop editorials / replies / errata / letters unless nothing else is left
    NOISE = re.compile(r"editorial|authors?' reply|author response|reply to|comment on|erratum|corrigendum|letter to the editor|in reply", re.I)
    keep = [h for h in hits if not NOISE.search(h.payload.get("title") or "")]
    if len(keep) >= top_k:
        hits = keep
    if rerank and hits:
        import math
        import inspect, torch
        ce = get_reranker(device)
        # CrossEncoder.predict applies a sigmoid by default; ask for raw logits so we don't sigmoid twice
        kw = {}
        params = inspect.signature(ce.predict).parameters
        if "activation_fn" in params:
            kw["activation_fn"] = torch.nn.Identity()
        elif "activation_fct" in params:
            kw["activation_fct"] = torch.nn.Identity()
        logits = ce.predict([(question, h.payload["text"]) for h in hits], batch_size=16, show_progress_bar=False, **kw)
        for h, l in zip(hits, logits):
            h.payload["_cos"] = round(float(h.score), 4)   # keep the embedding similarity for reference
            h.score = 1 / (1 + math.exp(-float(l)))         # sigmoid(logit) -> 0..1 relevance probability
        hits = sorted(hits, key=lambda h: h.score, reverse=True)
    if cite_boost:
        for h in hits:
            cb = h.payload.get("cited_by")
            if cb:
                h.score = h.score + cite_boost * math.log1p(cb)
        hits = sorted(hits, key=lambda h: h.score, reverse=True)
    # diversify: at most `per_doc` chunks per document
    seen, out = {}, []
    for h in hits:
        d = h.payload["doc_id"]
        if seen.get(d, 0) >= per_doc:
            continue
        seen[d] = seen.get(d, 0) + 1
        out.append(h)
        if len(out) >= top_k:
            break
    return out

def format_evidence(hits, max_words=320):
    lines = []
    for i, h in enumerate(hits, 1):
        p = h.payload
        tag = p["source"]
        if p.get("year"):
            tag += f" {p['year']}"
        if p.get("journal"):
            tag += f", {p['journal']}"
        if p.get("phases"):
            tag += f", {'/'.join(p['phases'])}"
        if p.get("section"):
            tag += f", {p['section'].replace('_', ' ')}"
        if p.get("type") in ("dissertation", "thesis") or "thesis" in str(p.get("type", "")).lower():
            tag += f", {p['type']}" + (f" - {p['institution']}" if p.get("institution") else "")
        if p.get("cited_by"):
            tag += f", cited {p['cited_by']}x"
        words = p["text"].split()
        body = " ".join(words[:max_words]) + (" ..." if len(words) > max_words else "")
        lines.append(f"[{i}] ({tag}) {body}")
    return "\n\n".join(lines)

# ---------------------------------------------------------------------------
def adapter_is_rag_ready():
    """True only if the adapter saw multi-source (RAFT) training data. A PubMedQA-only adapter learned
    'every [n] is a section of ONE abstract' and hallucinates trials/numbers on real multi-source RAG."""
    for d in (config.LORA_DIR, config.OUTPUT_DIR):
        f = os.path.join(d, "training_config.json")
        if os.path.exists(f):
            try:
                ds = str(json.load(open(f)).get("dataset", "")).lower()
                return any(k in ds for k in ("raft", "synth", "sft_v"))   # any multi-source RAG training data
            except Exception:
                return False
    return False

def load_llm(use_lora=True, max_seq_length=8192, force_lora=False):
    from unsloth import FastLanguageModel
    have = os.path.exists(os.path.join(config.LORA_DIR, "adapter_config.json"))
    path = config.LORA_DIR if (use_lora and have) else config.BASE_MODEL
    if use_lora and not have:
        print(f"[llm] no adapter at {config.LORA_DIR}; using base model")
    if use_lora and have and not force_lora and not adapter_is_rag_ready():
        print("[llm] adapter was trained on PubMedQA only (single-abstract format) and hallucinates on multi-source RAG;"
              " using BASE model. Train with RAFT data (run.bat raft -> run.bat train-raft) or pass --lora to force it.")
        path = config.BASE_MODEL
    print(f"[llm] loading {path}")
    model, tok = FastLanguageModel.from_pretrained(model_name=path, max_seq_length=max_seq_length,
                                                   dtype=None, load_in_4bit=True)
    FastLanguageModel.for_inference(model)
    model.used_adapter = (path == config.LORA_DIR)
    return model, tok

DRUG_SUFFIX = re.compile(r"\b[A-Za-z]{4,}(?:mab|nib|tib|sib|lisib|ciclib|vir|azine|apine|ridone|ipine|ostat|tide|stat|sartan|pril|olol|mide|zole|azole|xaban|gliptin|glutide|parin|cillin|mycin|cycline|dronate|fibrate|prazole|setron|triptan|vudine|navir|afil|lukast|caine|sone|olone|oxacin|fenac|profen|rubicin|platin|taxel|zumab|ximab|umab|onide|dipine|osin|terol|amine|azepam|azolam|barbital|thiazide|semide|actone|xin|san)\b", re.I)

def unsupported_claims(answer, evidence):
    """Numbers / drug-like names that appear in the answer but nowhere in the evidence block (hallucination smoke test)."""
    ev = evidence.lower()
    nums = {n for n in re.findall(r"\b\d+(?:\.\d+)?%?", answer) if len(n.strip('%')) > 1 and not re.fullmatch(r"(19|20)\d\d", n)}
    bad_nums = sorted(n for n in nums if n.lower() not in ev)
    drugs = {d for d in DRUG_SUFFIX.findall(answer)}
    bad_drugs = sorted(d for d in drugs if d.lower() not in ev)
    return bad_nums, bad_drugs

def generate(model, tok, prompt, max_new_tokens=700, temperature=0.3, stream=True):
    import torch
    from transformers import TextStreamer
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    ids = tok(prompt, return_tensors="pt").to(model.device)
    n_in = ids["input_ids"].shape[1]
    streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True) if stream else None
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                             temperature=max(temperature, 1e-5), top_p=0.9, repetition_penalty=1.1,
                             pad_token_id=tok.eos_token_id, streamer=streamer)
    return tok.decode(out[0][n_in:], skip_special_tokens=True).strip(), n_in

def references(answer, hits):
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer) if 0 < int(n) <= len(hits)})
    refs = []
    for n in cited:
        p = hits[n - 1].payload
        refs.append({"n": n, "source": p["source"], "id": p["doc_id"], "title": p.get("title", ""),
                     "year": p.get("year"), "url": p.get("url", "")})
    return refs

# ---------------------------------------------------------------------------
def answer_question(model, tok, client, embedder, question, a):
    hits = retrieve(client, embedder, question, a.top_k, a.source, a.since, a.topic,
                    doc_type=a.type, cite_boost=a.cite_boost, rerank=not a.no_rerank, device=a.device)
    if not hits:
        print("No evidence retrieved - ingest a topic first: python ingest.py --topic ... --pubmed N")
        return None
    evidence = format_evidence(hits)
    if a.retrieve_only:
        for i, h in enumerate(hits, 1):
            p = h.payload
            print(f"[{i}] {h.score:.3f} {p['source']:14s} {p.get('year') or '----'}  {p.get('title','')[:90]}\n     {p.get('url','')}")
        return {"question": question, "hits": [h.payload for h in hits]}
    print("\n" + "=" * 72 + f"\nQ: {question}\n" + "=" * 72)
    notes = ""
    if not a.single_pass:
        # Stage 1 - forced coverage: one line per excerpt so the synthesis cannot anchor on a single source
        stage1 = (f"{question}\n\nFor EACH excerpt [1] to [{len(hits)}] write exactly one line in this form:\n"
                  f"[n] RELEVANT or NOT RELEVANT - <intervention/compound studied>; <key finding with numbers if given>; "
                  f"<study type: RCT / meta-analysis / cohort / case report / review / textbook / preclinical>\n"
                  f"Do not skip any excerpt. No other text.")
        notes, _ = generate(model, tok, config.build_prompt(stage1, evidence), 500, 0.0, stream=False)
        if not a.json:
            print("-" * 72 + "\nSOURCE NOTES\n" + notes + "\n" + "-" * 72)
    q2 = question + "\n" + STRUCTURE
    if notes:
        q2 += ("\nYour own notes on the excerpts (use them; cite every RELEVANT source at least once, "
               "weight RCTs and meta-analyses over case reports and reviews):\n" + notes)
    prompt = config.build_prompt(q2, evidence)
    ans, n_in = generate(model, tok, prompt, a.max_new_tokens, a.temperature, stream=not a.json)
    refs = references(ans, hits)
    bad_nums, bad_drugs = unsupported_claims(ans, evidence)
    if not a.json and (bad_nums or bad_drugs):
        print(f"\n[check] NOT found in the evidence -> verify before trusting: numbers {bad_nums} drugs {bad_drugs}")
    if not a.json:
        print("\n" + "-" * 72 + "\nREFERENCES")
        for r in refs:
            print(f"[{r['n']}] {r['source']} {r['year'] or ''} - {r['title'][:100]}\n     {r['url']}")
        uncited = len(hits) - len(refs)
        print(f"({len(refs)} cited of {len(hits)} retrieved; prompt {n_in} tokens)")
    result = {"question": question, "answer": ans, "references": refs,
              "retrieved": [{"n": i + 1, **{k: h.payload.get(k) for k in ("source", "doc_id", "title", "year", "url")},
                             "score": h.score} for i, h in enumerate(hits)],
              "unsupported": {"numbers": bad_nums, "drugs": bad_drugs}, "source_notes": notes,
              "model": "lora" if getattr(model, "used_adapter", False) else "base", "timestamp": datetime.now().isoformat()}
    if a.json:
        print(json.dumps(result, indent=2))
    if a.save:
        os.makedirs(os.path.join(config.HERE, "runs"), exist_ok=True)
        fn = os.path.join(config.HERE, "runs", datetime.now().strftime("%Y%m%d-%H%M%S") + ".json")
        json.dump(result, open(fn, "w"), indent=2); print(f"[saved] {fn}")
    return result

PROBE_RE = re.compile(r"^[\s*#_]*CLARIFYING QUESTIONS", re.I)

def consult(model, tok, client, embedder, case, a):
    """Consult mode: the model may ask CLARIFYING QUESTIONS first; you answer; evidence is re-retrieved with the
    enriched case; then it gives ASSESSMENT / DIFFERENTIAL / PLAN / RED FLAGS / EVIDENCE / CONFIDENCE."""
    turns = [{"role": "user", "content": case}]
    query, hits, evidence, ans, n_in = case, [], "", "", 0
    print("\n" + "=" * 72 + f"\nCONSULT: {case}\n" + "=" * 72)
    for rnd in range(3):
        hits = retrieve(client, embedder, query, a.top_k, a.source, a.since, a.topic,
                        doc_type=a.type, cite_boost=a.cite_boost, rerank=not a.no_rerank, device=a.device)
        if not hits:
            print("No evidence retrieved."); return None
        evidence = format_evidence(hits)
        prompt = config.build_chat(turns, evidence, add_generation_prompt=True)
        ans, n_in = generate(model, tok, prompt, max(a.max_new_tokens, 1000), a.temperature, stream=not a.json)
        turns.append({"role": "assistant", "content": ans})
        if PROBE_RE.match(ans) and rnd < 2:
            if a.answers:
                reply, a.answers = a.answers, ""
                print(f"\n[answers] {reply}")
            elif a.json:
                break                                   # non-interactive: return the questions
            else:
                try:
                    reply = input("\nYour answers (blank = answer with what you have): ").strip()
                except (EOFError, KeyboardInterrupt):
                    reply = ""
            if not reply:
                turns.append({"role": "user", "content": "No further details available - give your best assessment with what you have."})
            else:
                turns.append({"role": "user", "content": reply})
                query = case + "\n" + reply             # re-retrieve with the specifics (labs, scores, meds)
            print("\n" + "-" * 72)
            continue
        break
    refs = references(ans, hits)
    bad_nums, bad_drugs = unsupported_claims(ans, evidence)
    if not a.json and (bad_nums or bad_drugs):
        print(f"\n[check] NOT found in the evidence -> verify before trusting: numbers {bad_nums} drugs {bad_drugs}")
    if not a.json:
        print("\n" + "-" * 72 + "\nREFERENCES")
        for r in refs:
            print(f"[{r['n']}] {r['source']} {r['year'] or ''} - {r['title'][:100]}\n     {r['url']}")
        print(f"({len(refs)} cited of {len(hits)} retrieved; prompt {n_in} tokens; {len(turns)} turns)")
    result = {"mode": "consult", "case": case, "turns": turns, "answer": ans, "references": refs,
              "retrieved": [{"n": i + 1, **{k: h.payload.get(k) for k in ("source", "doc_id", "title", "year", "url")},
                             "score": h.score} for i, h in enumerate(hits)],
              "unsupported": {"numbers": bad_nums, "drugs": bad_drugs}, "probed": any(PROBE_RE.match(t["content"]) for t in turns if t["role"] == "assistant"),
              "model": "lora" if getattr(model, "used_adapter", False) else "base", "timestamp": datetime.now().isoformat()}
    if a.json:
        print(json.dumps(result, indent=2))
    if a.save:
        os.makedirs(os.path.join(config.HERE, "runs"), exist_ok=True)
        fn = os.path.join(config.HERE, "runs", datetime.now().strftime("%Y%m%d-%H%M%S") + "-consult.json")
        json.dump(result, open(fn, "w"), indent=2); print(f"[saved] {fn}")
    return result

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--question", "-q", default="")
    ap.add_argument("--top_k", type=int, default=8)
    ap.add_argument("--source", choices=["pubmed", "pmc", "openalex", "oai", "s2", "arxiv", "core", "textbook", "clinicaltrials", "opentargets", "fda_label", "pdf", "drugbank"], default=None)
    ap.add_argument("--since", type=int, default=None)
    ap.add_argument("--type", default=None, help="restrict to a work type, e.g. dissertation (OpenAlex records)")
    ap.add_argument("--no_rerank", action="store_true", help="skip the cross-encoder reranker (faster, worse)")
    ap.add_argument("--cite_boost", type=float, default=0.005, help="citation-count boost weight (OpenAlex records only, tie-breaker scale); 0 = off")
    ap.add_argument("--topic", default=None, help="restrict to a topic you ingested (exact string)")
    ap.add_argument("--max_new_tokens", type=int, default=700)
    ap.add_argument("--single_pass", action="store_true", help="skip the per-source notes stage (old behaviour)")
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--no-lora", dest="no_lora", action="store_true", help="base model, never the adapter")
    ap.add_argument("--lora", dest="force_lora", action="store_true", help="force the adapter even if it was trained on PubMedQA only")
    ap.add_argument("--retrieve-only", dest="retrieve_only", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--save", action="store_true", help="save each result to runs/*.json")
    ap.add_argument("--consult", action="store_true", help="consult mode: model asks clarifying questions first, then gives ASSESSMENT/PLAN")
    ap.add_argument("--answers", default="", help="consult mode, non-interactive: your answers to the clarifying questions")
    a = ap.parse_args()

    device = config.pick_gpu(config.RAG_GPU_NAME)
    a.device = device
    client = ingest.get_qdrant()
    if not client.collection_exists(config.COLLECTION):
        print("Qdrant collection is empty. Run:  python ingest.py --topic \"...\" --pubmed 2000 --trials 500 --opentargets")
        sys.exit(1)
    embedder = ingest.get_embedder(device)
    model = tok = None
    if not a.retrieve_only:
        model, tok = load_llm(use_lora=not a.no_lora, force_lora=a.force_lora)

    ask = consult if a.consult else answer_question
    if a.question:
        ask(model, tok, client, embedder, a.question, a); client.close(); return
    print(("Interactive CONSULT - describe the case like you would to a colleague" if a.consult else "Interactive biomedical RAG") + " (type 'quit' to exit)")
    while True:
        try:
            q = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("quit", "exit", "q"):
            break
        if q:
            ask(model, tok, client, embedder, q, a)
    client.close()

if __name__ == "__main__":
    main()
