"""
RAFT dataset builder - synthetic evidence-grounded Q/A from YOUR corpus
=======================================================================
For each sampled chunk in Qdrant: write a question the chunk answers + a cited answer,
then package it with distractor chunks (hard negatives from other documents) so the
model learns to pick the right evidence and ignore the rest.
(Retrieval-Augmented Fine-Tuning, Zhang et al. 2024.)

Output: data/raft.jsonl  {question, context, answer, topic, source, doc_id}
Train on it:  python train_medical_model.py --dataset pubmedqa,data/raft.jsonl

Usage:
    python make_raft.py --n 3000                       # local Llama on the RAG GPU (~1.5 h)
    python make_raft.py --n 3000 --gen anthropic       # needs ANTHROPIC_API_KEY (faster, better)
    python make_raft.py --n 3000 --gen kimi --resume   # Kimi K2 via Moonshot API (MOONSHOT_API_KEY in secrets.env) ~20 min, ~$5
    python make_raft.py --n 200 --gen local --resume   # top up / resume
"""
import argparse, json, os, random, re, sys, time
import config
config.pin_gpu_env(config.RAG_GPU_NAME)
import ingest

OUT = os.path.join(config.HERE, "data", "raft.jsonl")
SOURCES = ["pubmed", "pmc", "fda_label", "clinicaltrials", "openalex", "pdf"]

GEN_INSTR = """You are creating training data for a biomedical research assistant.
Below is ONE evidence excerpt. Write:
1. A specific, natural clinical or mechanistic question that this excerpt answers (not "what does this say"; ask the way a clinician or researcher would).
2. A 3-6 sentence answer grounded ONLY in the excerpt, citing it as [{k}] after each claim it supports. Include numbers/effect sizes if present. State uncertainty if the excerpt is preliminary.
3. End with exactly one line: "Conclusion: yes" / "Conclusion: no" / "Conclusion: maybe" - whether the excerpt supports the intervention/claim the question asks about.

Return ONLY JSON: {{"question": "...", "answer": "..."}}

Excerpt [{k}]:
{text}"""

SYNTH_INSTR = """You are creating training data for a biomedical research assistant that answers questions like
"which compounds or interventions have evidence for improving <condition>?" from several retrieved sources.

Below are {k} evidence excerpts from DIFFERENT documents on a related topic. Write:
1. ONE broad research question that requires combining at least 3 of the excerpts (about treatments, compounds,
   mechanisms or outcomes for a condition) - ask it the way a clinician-scientist would. Do not mention "excerpts".
2. An answer in EXACTLY this format:
HYPOTHESIS: one or two sentences on the most promising treatment direction supported by the excerpts.
MECHANISM: the biological rationale, citing excerpts as [n].
SUPPORTING EVIDENCE: 3-6 bullets; each cites one [n] and states its key finding with numbers if present. If a trial was negative or neutral, say so explicitly.
GAPS & CONTRADICTIONS: what is missing, conflicting, or only preclinical, citing [n] where relevant.
CONFIDENCE: low / medium / high, one sentence why.
Conclusion: yes / no / maybe - is there credible evidence for an effective intervention here?

Rules: cite ONLY facts that appear in the excerpts; never invent drugs, trials or numbers; cite at least 3 different [n];
ignore excerpts that are irrelevant to the question (do not force-cite them).

Return ONLY JSON: {{"question": "...", "answer": "..."}}

{evidence}"""

def neighbours(client, point, k=4, topic_only=True):
    """k nearest chunks from OTHER documents (same topic if possible) - the multi-source evidence set."""
    from qdrant_client.models import Filter, FieldCondition, MatchValue
    must_not = [FieldCondition(key="doc_id", match=MatchValue(value=point.payload["doc_id"]))]
    must = [FieldCondition(key="topic", match=MatchValue(value=point.payload["topic"]))] if topic_only and point.payload.get("topic") else []
    res = client.query_points(config.COLLECTION, query=point.vector, limit=40, query_filter=Filter(must=must, must_not=must_not),
                              with_payload=True).points
    seen, out = set(), []
    for h in res:
        d = h.payload["doc_id"]
        if d in seen or len(h.payload.get("text", "").split()) < 80:
            continue
        seen.add(d); out.append(h.payload)
        if len(out) >= k:
            break
    return out

# ---------------------------------------------------------------------------
def sample_chunks(client, n, min_words=120, seed=42):
    """Round-robin across topics so no single query dominates."""
    from qdrant_client.models import Filter, FieldCondition, MatchAny
    rng = random.Random(seed)
    by_topic: dict[str, list] = {}
    nxt = None
    flt = Filter(must=[FieldCondition(key="source", match=MatchAny(any=SOURCES))])
    while True:
        pts, nxt = client.scroll(config.COLLECTION, scroll_filter=flt, limit=1000, offset=nxt,
                                 with_payload=True, with_vectors=True)
        for p in pts:
            t = p.payload.get("text", "")
            if len(t.split()) >= min_words:
                by_topic.setdefault(p.payload.get("topic", "?"), []).append(p)
        if nxt is None:
            break
    for v in by_topic.values():
        rng.shuffle(v)
    print(f"[sample] {sum(len(v) for v in by_topic.values()):,} eligible chunks across {len(by_topic)} topics")
    out, keys = [], sorted(by_topic)
    while len(out) < n and any(by_topic[k] for k in keys):
        for k in keys:
            if by_topic[k] and len(out) < n:
                out.append(by_topic[k].pop())
    return out

def distractors(client, point, k_hard=2, k_rand=1, seed=0):
    """Hard negatives = nearest chunks from OTHER documents; plus a random one."""
    from qdrant_client.models import Filter, FieldCondition, MatchValue
    flt = Filter(must_not=[FieldCondition(key="doc_id", match=MatchValue(value=point.payload["doc_id"]))])
    res = client.query_points(config.COLLECTION, query=point.vector, limit=12, query_filter=flt, with_payload=True).points
    seen, hard = set(), []
    for h in res[2:]:          # skip the 2 most similar - they may be near-duplicates / same trial
        d = h.payload["doc_id"]
        if d in seen:
            continue
        seen.add(d); hard.append(h.payload)
        if len(hard) >= k_hard:
            break
    rnd = []
    if k_rand:
        pts, _ = client.scroll(config.COLLECTION, limit=1, offset=random.randint(0, 10_000), with_payload=True)
        rnd = [p.payload for p in pts if p.payload["doc_id"] != point.payload["doc_id"]]
    return hard + rnd

def evidence_block(chunks, max_words=320):
    lines = []
    for i, p in enumerate(chunks, 1):
        tag = p["source"] + (f" {p['year']}" if p.get("year") else "")
        body = " ".join(p["text"].split()[:max_words])
        lines.append(f"[{i}] ({tag}) {body}")
    return "\n\n".join(lines)

# ---------------------------------------------------------------------------
class LocalGen:
    def __init__(self, batch=8):
        from unsloth import FastLanguageModel
        print(f"[gen] loading {config.BASE_MODEL} (local)")
        self.model, self.tok = FastLanguageModel.from_pretrained(config.BASE_MODEL, max_seq_length=4096,
                                                                 dtype=None, load_in_4bit=True)
        FastLanguageModel.for_inference(self.model)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.batch = batch
    def __call__(self, prompts: list[str]) -> list[str]:
        import torch
        outs = []
        for i in range(0, len(prompts), self.batch):
            msgs = [[{"role": "user", "content": p}] for p in prompts[i:i+self.batch]]
            texts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
            enc = self.tok(texts, return_tensors="pt", padding=True).to(self.model.device)
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=400, do_sample=True, temperature=0.7, top_p=0.9,
                                          pad_token_id=self.tok.pad_token_id)
            for row in gen[:, enc["input_ids"].shape[1]:]:
                outs.append(self.tok.decode(row, skip_special_tokens=True))
        return outs

class AnthropicGen:
    def __init__(self):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-5")
        print(f"[gen] Anthropic {self.model}")
    def __call__(self, prompts):
        outs = []
        for p in prompts:
            for attempt in range(4):
                try:
                    r = self.client.messages.create(model=self.model, max_tokens=600,
                                                    messages=[{"role": "user", "content": p}])
                    outs.append(r.content[0].text); break
                except Exception as e:
                    if attempt == 3:
                        outs.append(""); print(f"[gen] failed: {e!r}")
                    time.sleep(2 * (attempt + 1))
        return outs

PRESETS = {   # name -> (base_url, key env var(s), default model, default workers)
    "kimi":     ("https://api.moonshot.ai/v1", ("MOONSHOT_API_KEY", "KIMI_API_KEY"), "kimi-k2.6", 8),
    "openai":   ("https://api.openai.com/v1", ("OPENAI_API_KEY",), "gpt-4.1-mini", 8),
    "deepseek": ("https://api.deepseek.com/v1", ("DEEPSEEK_API_KEY",), "deepseek-chat", 8),
    "lmstudio": ("http://localhost:1234/v1", (), "", 2),     # LM Studio local server: model = whatever is loaded (set LMSTUDIO_MODEL)
}

class OpenAIGen:
    """Any OpenAI-compatible chat endpoint (Kimi/Moonshot, OpenAI, DeepSeek, LM Studio). Parallel requests via threads."""
    def __init__(self, preset="kimi"):
        import requests
        base, key_envs, model, workers = PRESETS[preset]
        self.base = os.environ.get(f"{preset.upper()}_BASE_URL", os.environ.get("OPENAI_BASE_URL", base) if preset == "openai" else base).rstrip("/")
        self.key = next((os.environ[k] for k in key_envs if os.environ.get(k)), "")
        if key_envs and not self.key:
            sys.exit(f"[gen] set {key_envs[0]} in secrets.env (see secrets.env.example)")
        self.model = os.environ.get(f"{preset.upper()}_MODEL", model)
        if not self.model:
            sys.exit(f"[gen] set {preset.upper()}_MODEL to the model id loaded in {preset}")
        self.workers = int(os.environ.get("GEN_WORKERS", workers))
        # kimi-k2.x only accepts temperature=1 (reasoning models); others get 0.6. GEN_TEMPERATURE overrides, "none" omits.
        t = os.environ.get("GEN_TEMPERATURE", "none" if preset == "kimi" else "0.6")
        self.temperature = None if t.lower() == "none" else float(t)
        self._logged = False
        self.preset = preset
        self.sess = requests.Session()
        self.sess.headers.update({"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
        print(f"[gen] {preset}: {self.model} @ {self.base} ({self.workers} parallel)")
    def _one(self, prompt):
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 3000}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.preset == "kimi" and os.environ.get("KIMI_THINKING", "disabled") == "disabled" and "k2.6" in self.model:
            body["thinking"] = {"type": "disabled"}       # no chain-of-thought: 5-10x faster, plenty for Q/A writing
        for attempt in range(5):
            try:
                r = self.sess.post(self.base + "/chat/completions", json=body, timeout=120)
                if r.status_code in (429, 500, 502, 503, 504):
                    if "insufficient balance" in r.text or "suspended" in r.text:
                        print(f"\n[gen] ACCOUNT OUT OF CREDIT - stopping. Top up at the provider console, then re-run with --resume.\n{r.text[:300]}")
                        os._exit(3)
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                if r.status_code >= 400:
                    print(f"[gen] {r.status_code}: {r.text[:300]}"); return ""
                msg = r.json()["choices"][0]["message"]
                out = msg.get("content") or ""
                if not out.strip():                       # reasoning models may put everything in reasoning_content
                    out = msg.get("reasoning_content") or ""
                if not self._logged:
                    self._logged = True
                    print(f"[gen] first raw response ({r.json()['choices'][0].get('finish_reason')}): {out[:400]!r}")
                return out
            except Exception as e:
                if attempt == 4:
                    print(f"[gen] failed: {e!r}"); return ""
                time.sleep(3 * (attempt + 1))
        return ""
    def __call__(self, prompts):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(self._one, prompts))

def parse_json(s: str):
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        q, a = d.get("question", "").strip(), d.get("answer", "").strip()
        if len(q) < 15 or len(a) < 60:
            return None
        if not re.search(r"conclusion:\s*(yes|no|maybe)", a, re.I):
            a = a.rstrip() + "\n\nConclusion: maybe."
        return q, a
    except Exception:
        return None

# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--gen", choices=["local", "anthropic", "kimi", "openai", "deepseek", "lmstudio"], default="local",
                    help="local = Llama on the RAG GPU; kimi/openai/deepseek = hosted API (key in secrets.env); lmstudio = LM Studio server")
    ap.add_argument("--batch", type=int, default=8, help="local generation batch size")
    ap.add_argument("--distractors", type=int, default=3)
    ap.add_argument("--resume", action="store_true", help="append to existing data/raft.jsonl, skipping done doc_ids")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mode", choices=["single", "synth"], default="single",
                    help="single = one gold chunk + distractors (short cited answer); synth = 4-5 related chunks from different "
                         "documents -> broad question + HYPOTHESIS/MECHANISM/EVIDENCE/GAPS/CONFIDENCE answer citing >=3 sources")
    ap.add_argument("--out", default="", help="output file (default data/raft.jsonl, or data/raft_synth.jsonl for --mode synth)")
    a = ap.parse_args()
    random.seed(a.seed)
    global OUT
    if a.out:
        OUT = a.out if os.path.isabs(a.out) else os.path.join(config.HERE, a.out)
    elif a.mode == "synth":
        OUT = os.path.join(config.HERE, "data", "raft_synth.jsonl")

    done = set()
    if a.resume and os.path.exists(OUT):
        for line in open(OUT, encoding="utf-8"):
            try: done.add(json.loads(line)["chunk_id"])
            except Exception: pass
        print(f"[resume] {len(done)} samples already in {OUT}")
    elif os.path.exists(OUT):
        os.replace(OUT, OUT + ".bak"); print(f"[out] previous file moved to {OUT}.bak")

    client = None
    for attempt in range(720):            # the embedded DB is single-process: wait (up to 12 h) for corpus/query to finish
        try:
            client = ingest.get_qdrant(); break
        except RuntimeError as e:
            if "already accessed" not in str(e):
                raise
            if attempt == 0:
                print("[qdrant] vector DB busy (corpus/query running) - waiting for it to finish before sampling ...")
            time.sleep(60)
    if client is None:
        sys.exit("[qdrant] still locked after 12 h - giving up")
    pts = [p for p in sample_chunks(client, a.n + len(done), seed=a.seed) if str(p.id) not in done][:a.n]
    print(f"[sample] generating for {len(pts)} chunks")
    gen = LocalGen(a.batch) if a.gen == "local" else AnthropicGen() if a.gen == "anthropic" else OpenAIGen(a.gen)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    kept = 0; _bad = [0]
    with open(OUT, "a", encoding="utf-8", errors="replace") as f:
        B = a.batch if a.gen == "local" else (gen.workers * 4 if isinstance(gen, OpenAIGen) else 8)
        for i in range(0, len(pts), B):
            batch = pts[i:i+B]
            items = []
            for p in batch:
                if a.mode == "synth":
                    nb = neighbours(client, p, k=4)
                    if len(nb) < 3:
                        continue
                    ds = distractors(client, p, k_hard=0, k_rand=1)          # one random off-topic distractor
                    chunks = nb + [p.payload] + ds
                    random.shuffle(chunks)
                    k = chunks.index(p.payload) + 1
                    items.append((p, chunks, k))
                else:
                    ds = distractors(client, p, k_hard=max(0, a.distractors - 1), k_rand=1 if a.distractors else 0)
                    chunks = ds + [p.payload]
                    random.shuffle(chunks)
                    k = chunks.index(p.payload) + 1
                    items.append((p, chunks, k))
            if a.mode == "synth":
                prompts = [SYNTH_INSTR.format(k=len(chunks), evidence=evidence_block(chunks)) for _, chunks, _ in items]
            else:
                prompts = [GEN_INSTR.format(k=k, text=" ".join(p.payload["text"].split()[:400])) for p, _, k in items]
            outs = gen(prompts)
            for (p, chunks, k), out in zip(items, outs):
                parsed = parse_json(out)
                if not parsed:
                    if _bad[0] < 3:
                        _bad[0] += 1; print(f"[raft] unparsable response #{_bad[0]}: {out[:300]!r}")
                    continue
                q, ans = parsed
                if a.mode == "synth":
                    if len(set(re.findall(r"\[(\d+)\]", ans))) < 3 or "SUPPORTING EVIDENCE" not in ans or "CONFIDENCE" not in ans:
                        continue
                if a.mode == "synth":
                    q = q.rstrip() + "\n" + config.STRUCTURE      # same instruction block rag_query appends at inference
                rec = {"question": q, "context": evidence_block(chunks), "answer": ans, "mode": a.mode,
                       "topic": p.payload.get("topic"), "source": p.payload["source"], "doc_id": p.payload["doc_id"],
                       "chunk_id": str(p.id), "gold_index": k}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); kept += 1
            f.flush()
            print(f"[raft] {kept} samples kept / {min(i+B, len(pts))} chunks processed", end="\r")
    print(f"\n[done] {kept} new samples -> {OUT}  (total {kept + len(done)})")
    print("Next:  python train_medical_model.py --dataset pubmedqa,data/raft.jsonl")
    client.close()

if __name__ == "__main__":
    main()
