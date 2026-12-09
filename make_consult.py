"""
Consult-dialogue dataset builder - teaches the model to PROBE like a consultant before answering
==============================================================================================
For each seed chunk: gather 4 related chunks from other documents (same neighbours() as synth mode),
then have Kimi write a realistic colleague-to-colleague consult:

    colleague : under-specified case + question            (user)
    consultant: CLARIFYING QUESTIONS: 1-4 targeted questions (assistant)   <- loss on this
    colleague : the answers, with numbers                   (user)
    consultant: ASSESSMENT / DIFFERENTIAL / PLAN / RED FLAGS / EVIDENCE [n] / CONFIDENCE  (assistant)  <- and this

~20% of cases are fully specified or pure literature questions and get a DIRECT answer (no probe),
so the model learns when NOT to ask.

Output: data/consult.jsonl  {context, turns:[{role,content}...], kind: probe|direct, topic, source, doc_id, chunk_id}
Train:  python train_medical_model.py --dataset pubmedqa,data/sft_v4.jsonl,data/consult.jsonl*2 --responses_only
Query:  python rag_query.py --consult            (interactive: answers the consultant's questions, then final)

Usage:
    python make_consult.py --n 1500 --gen kimi --resume          # ~$5, ~30 min with 8 workers
    python make_consult.py --n 100 --gen kimi --out data/consult_eval.jsonl --seed 7   # held-out eval set
"""
import argparse, json, os, random, re, sys, time
import config
config.pin_gpu_env(config.RAG_GPU_NAME)
import ingest
import make_raft as mr

OUT = os.path.join(config.HERE, "data", "consult.jsonl")
SOURCES = ["pubmed", "pmc", "fda_label", "clinicaltrials", "openalex", "pdf", "textbook", "oai", "s2"]

PROBE_INSTR = """You are creating training data for a hepatology / internal-medicine CONSULTANT model that talks to physician
colleagues (not patients). The model must learn to ask for the facts that change management BEFORE answering.

Below are {k} evidence excerpts from DIFFERENT documents on a related topic (some may be irrelevant - ignore those).
Write ONE realistic 4-message consult as JSON with these keys:

"case": the colleague's opening message, 2-5 sentences, clinical shorthand as a physician writes it. A specific patient
  or scenario in the excerpts' topic area, deliberately UNDER-SPECIFIED: it omits 2-4 facts that would change the
  recommendation (examples: etiology, MELD / Child-Pugh, ascites, HE grade, creatinine or AKI stage, varices / bleeding
  history, current meds incl. beta-blockers / diuretics / lactulose / rifaximin, alcohol use, infection / SBP, prior
  therapies, ECOG, weight, renal function, drug allergies). End with the actual question.
"probe": the consultant's reply. First line exactly "CLARIFYING QUESTIONS:" then 2-4 numbered questions, one sentence each,
  each ending with a short parenthetical on why it matters. Ask ONLY for the missing facts. Do not answer yet.
"reply": the colleague answers every question with specific values (labs, scores, doses, timelines). 2-5 sentences.
"assessment": the consultant's final answer, grounded ONLY in the excerpts, in EXACTLY this format:
ASSESSMENT: 1-3 sentences - what is going on, severity, what the colleague's answers changed.
DIFFERENTIAL & CONTRIBUTORS: what else to consider or exclude, citing [n] where an excerpt applies.
PLAN: numbered, concrete items - interventions, doses and adjustments for hepatic/renal impairment, contraindications,
  what to stop or avoid. Cite [n] for every item the excerpts support. If an item is standard of care but not in the
  excerpts, mark it "(not in excerpts)" - never present it as cited.
RED FLAGS & MONITORING: what to watch, thresholds, when to escalate (ICU, transplant evaluation, referral).
EVIDENCE: 3-6 bullets; each cites one [n] with its key finding (numbers if present) and study type (RCT / meta-analysis /
  cohort / case report / review / textbook / label / preclinical). Negative or neutral trials stated as such.
CONFIDENCE: low / medium / high - one sentence why.

Rules: cite at least 3 different [n] (minimum 2 if only two excerpts are on point); cite only what the excerpts actually
state; never invent drugs, trials, doses or numbers; section headers exactly as written above, plain text, no markdown
bold or bullets on the headers; colleague-level terseness; no disclaimers, no "consult a specialist".

Return ONLY JSON: {{"case": "...", "probe": "...", "reply": "...", "assessment": "..."}}

{evidence}"""

DIRECT_INSTR = """You are creating training data for a hepatology / internal-medicine CONSULTANT model that talks to physician
colleagues. This example teaches the model when NOT to ask questions: the case is already fully specified, or it is a
pure literature question that needs no patient details.

Below are {k} evidence excerpts from DIFFERENT documents on a related topic (some may be irrelevant - ignore those).
Write ONE 2-message consult as JSON:

"case": the colleague's message, 2-6 sentences in clinical shorthand. EITHER a fully specified patient (etiology, severity
  score, relevant labs, current meds, complications all stated) OR a literature question ("what is the evidence for X in Y").
  End with the question.
"assessment": the consultant's answer, grounded ONLY in the excerpts, in EXACTLY this format:
ASSESSMENT: 1-3 sentences.
DIFFERENTIAL & CONTRIBUTORS: citing [n] where an excerpt applies (for a literature question: competing interpretations).
PLAN: numbered, concrete; cite [n] for every item the excerpts support; mark uncited standard-of-care items "(not in excerpts)".
RED FLAGS & MONITORING: what to watch and when to escalate.
EVIDENCE: 3-6 bullets, each citing one [n] with key finding and study type; negative trials stated as negative.
CONFIDENCE: low / medium / high - one sentence why.

Rules: cite at least 3 different [n] (minimum 2 if only two excerpts are on point); never invent drugs, trials, doses or
numbers; section headers exactly as written above, plain text, no markdown; terse; no disclaimers.

Return ONLY JSON: {{"case": "...", "assessment": "..."}}

{evidence}"""

REQUIRED = ("ASSESSMENT:", "PLAN:", "EVIDENCE:", "CONFIDENCE:")

def _load_json(s: str):
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s.strip(), flags=re.M)
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        return None
    raw = m.group(0)
    for attempt in (raw, raw.replace("\t", " ")):
        try:
            return json.loads(attempt, strict=False)       # strict=False: literal newlines inside strings are OK
        except Exception:
            pass
    d = {}                                                   # last resort: pull each field out by regex
    for key in ("case", "probe", "reply", "assessment"):
        mm = re.search(r'"%s"\s*:\s*"(.*?)"\s*(?:,\s*"(?:case|probe|reply|assessment)"\s*:|\})' % key, raw, re.S)
        if mm:
            d[key] = mm.group(1).encode().decode("unicode_escape", errors="ignore") if "\\n" in mm.group(1) else mm.group(1)
    return d or None

HEADER_RE = re.compile(r"^[ \t*#_>-]*(ASSESSMENT|DIFFERENTIAL(?: & CONTRIBUTORS| AND CONTRIBUTORS)?|PLAN|RED FLAGS(?: & MONITORING| AND MONITORING)?|EVIDENCE|CONFIDENCE|CLARIFYING QUESTIONS)[ \t*_]*(?::|\u2014|\u2013| - )?[ \t*_-]*",
                       re.I | re.M)
CANON = {"DIFFERENTIAL": "DIFFERENTIAL & CONTRIBUTORS", "DIFFERENTIAL AND CONTRIBUTORS": "DIFFERENTIAL & CONTRIBUTORS",
         "RED FLAGS": "RED FLAGS & MONITORING", "RED FLAGS AND MONITORING": "RED FLAGS & MONITORING"}
def canon(text: str) -> str:
    """Normalise section headers: strip markdown bold/hashes, upper-case, force the trailing colon."""
    text = text.replace("\u2022", "-")
    text = re.sub(r"\[(\d+)\s*[-\u2013]\s*(\d+)\]", lambda m: " ".join(f"[{i}]" for i in range(int(m.group(1)), int(m.group(2)) + 1)), text)   # [1-3]
    text = re.sub(r"\[(\d+(?:\s*,\s*\d+)+)\]", lambda m: " ".join(f"[{i.strip()}]" for i in m.group(1).split(",")), text)         # [1, 3]
    return HEADER_RE.sub(lambda m: CANON.get(m.group(1).upper(), m.group(1).upper()) + ": ", text).replace(":  ", ": ")

REJECT = {}
def parse(s: str, kind: str):
    def rej(why):
        REJECT[why] = REJECT.get(why, 0) + 1
        return None
    d = _load_json(s)
    if not d:
        return rej("json")
    case, ans = (d.get("case") or "").strip(), canon((d.get("assessment") or "").strip())
    if len(case) < 40:
        return rej("short_case")
    if len(ans) < 200:
        return rej("short_answer")
    missing = [k for k in REQUIRED if k not in ans]
    if missing:
        return rej("missing_" + missing[0].strip(":").split()[0].lower())
    if len(set(re.findall(r"\[(\d+)\]", ans))) < 2:        # ask for 3, accept 2 (often only 2 excerpts are on point)
        return rej("lt2_cites")
    if kind == "probe":
        probe, reply = canon((d.get("probe") or "").strip()), (d.get("reply") or "").strip()
        if not probe.upper().startswith("CLARIFYING QUESTIONS"):
            return rej("probe_header")
        if not re.search(r"^\s*[1-4][.)]", probe, re.M):
            return rej("probe_numbering")
        if len(reply) < 30:
            return rej("short_reply")
        turns = [{"role": "user", "content": case}, {"role": "assistant", "content": probe},
                 {"role": "user", "content": reply}, {"role": "assistant", "content": ans}]
    else:
        turns = [{"role": "user", "content": case}, {"role": "assistant", "content": ans}]
    return turns

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--gen", choices=["kimi", "openai", "deepseek", "lmstudio", "anthropic"], default="kimi")
    ap.add_argument("--direct_frac", type=float, default=0.2, help="share of no-probe (direct answer) examples")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    random.seed(a.seed)
    global OUT
    if a.out:
        OUT = a.out if os.path.isabs(a.out) else os.path.join(config.HERE, a.out)

    done = set()
    if a.resume and os.path.exists(OUT):
        for line in open(OUT, encoding="utf-8"):
            try: done.add(json.loads(line)["chunk_id"])
            except Exception: pass
        print(f"[resume] {len(done)} dialogues already in {OUT}")
    elif os.path.exists(OUT):
        os.replace(OUT, OUT + ".bak"); print(f"[out] previous file moved to {OUT}.bak")

    client = None
    for attempt in range(720):
        try:
            client = ingest.get_qdrant(); break
        except RuntimeError as e:
            if "already accessed" not in str(e):
                raise
            if attempt == 0:
                print("[qdrant] vector DB busy (corpus/query running) - waiting ...")
            time.sleep(60)
    if client is None:
        sys.exit("[qdrant] still locked after 12 h - giving up")
    mr.SOURCES[:] = SOURCES
    pts = [p for p in mr.sample_chunks(client, a.n + len(done), seed=a.seed) if str(p.id) not in done][:a.n]
    print(f"[sample] generating for {len(pts)} seed chunks ({a.direct_frac:.0%} direct)")
    gen = mr.AnthropicGen() if a.gen == "anthropic" else mr.OpenAIGen(a.gen)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    kept = {"probe": 0, "direct": 0}; bad = 0
    B = gen.workers * 4 if isinstance(gen, mr.OpenAIGen) else 8
    with open(OUT, "a", encoding="utf-8", errors="replace") as f:
        for i in range(0, len(pts), B):
            items = []
            for p in pts[i:i+B]:
                nb = mr.neighbours(client, p, k=4)
                if len(nb) < 3:
                    continue
                chunks = nb + [p.payload] + mr.distractors(client, p, k_hard=0, k_rand=1)
                random.shuffle(chunks)
                kind = "direct" if random.random() < a.direct_frac else "probe"
                items.append((p, chunks, kind))
            prompts = [(DIRECT_INSTR if kind == "direct" else PROBE_INSTR).format(k=len(chunks), evidence=mr.evidence_block(chunks))
                       for _, chunks, kind in items]
            outs = gen(prompts)
            for (p, chunks, kind), out in zip(items, outs):
                turns = parse(out, kind)
                if not turns:
                    bad += 1
                    if bad <= 3:
                        print(f"[consult] rejected #{bad} ({list(REJECT)[-1]}): ...{out[-400:]!r}")
                    continue
                rec = {"context": mr.evidence_block(chunks), "turns": turns, "kind": kind,
                       "topic": p.payload.get("topic"), "source": p.payload["source"], "doc_id": p.payload["doc_id"],
                       "chunk_id": str(p.id)}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); kept[kind] += 1
            f.flush()
            print(f"[consult] kept probe={kept['probe']} direct={kept['direct']} bad={bad} {dict(sorted(REJECT.items(), key=lambda x: -x[1]))} / {min(i+B, len(pts))} seeds", end="\r")
    print(f"\n[done] {sum(kept.values())} new dialogues -> {OUT}  (total {sum(kept.values()) + len(done)})")
    print("Next:  TRAIN_V5.bat   (or: python train_medical_model.py --dataset pubmedqa,data/sft_v4.jsonl,data/consult.jsonl*2 --responses_only)")
    client.close()

if __name__ == "__main__":
    main()
