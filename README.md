# WebHepatology

**Evidence-grounded biomedical AI: retrieval, QLoRA fine-tuning, and measured dialogue behavior.**

WebHepatology combines Llama 3.1 8B with biomedical retrieval to explore cited treatment hypotheses and multi-turn research consults. The project connects corpus engineering, synthetic training data, adapter iteration, and separate evaluations of knowledge and dialogue behavior.

> **Disclaimer:** This is a research project. It is **not medical advice** and is **not intended for clinical use**. Do not use this system to make treatment decisions. Always consult a qualified healthcare professional.

[![WebHepatology pipeline: biomedical sources, Qdrant and nomic embeddings, Llama 3.1 8B with QLoRA, and a cited research answer.](docs/assets/hep_pipeline.webp)](docs/SLIDE_GALLERY.md#1-from-evidence-to-a-cited-answer)

[Read the portfolio case study](docs/PORTFOLIO_CASE_STUDY.md) · [View the two-slide gallery](docs/SLIDE_GALLERY.md) · [Inspect evaluation outputs](runs/)

### Results at a glance

| Evaluation | Base → v6 adapter | What it measures |
|---|---|---|
| Held-out consult probe accuracy | 80.9% → 100% | Ask-versus-answer behavior against reference labels; 68 cases |
| Held-out consult plan quality | 1.63 → 2.99 / 5 | Kimi-judged agreement with reference plans and supplied evidence; 68 cases |
| Closed-book MedQA accuracy | 58.6% → 54.7% | Binary correct/incorrect scoring of four-option answers; 1,273 questions |

The consult evaluation uses stored evidence blocks. The MCQ scores are closed-book and are not RAG results. The adapter improved measured dialogue behavior while losing some MCQ accuracy; neither evaluation establishes clinical readiness. See [full results and methodology](#evaluation-results).

**Project scale (owner-reported):** 20,000+ indexed chunks and six QLoRA adapter iterations. Public result files document comparisons for the base model and v4–v6; see the [case study's evidence notes](docs/PORTFOLIO_CASE_STUDY.md#evidence-and-reproducibility).

## What It Does

WebHepatology is a biomedical treatment-hypothesis system focused on hepatology and related conditions. Given a clinical question, it retrieves evidence from a curated corpus of biomedical literature and generates a structured, citation-backed response.

Two modes:

- **RAG query** — single-turn: takes a clinical question, retrieves evidence from the vector database, and produces a structured answer with hypothesis, mechanism, supporting evidence, gaps, and confidence level.
- **Consult** — multi-turn: acts as a hepatology/internal-medicine consultant. Probes for missing clinical facts (etiology, MELD/Child-Pugh, renal function, current meds, etc.) before answering, then provides assessment, differential, plan with doses, red flags, and cited evidence.

## Architecture

```
                   ┌──────────────────────────────────┐
                   │  Llama 3.1 8B Instruct (4-bit)   │
                   │  + QLoRA adapter (consult-tuned)  │
                   └──────────────┬───────────────────┘
                                  │
                   ┌──────────────▼───────────────────┐
                   │       Prompt (Llama-3 chat)       │
                   │  system + evidence + question     │
                   └──────────────┬───────────────────┘
                                  │
              ┌───────────────────▼────────────────────┐
              │  Retrieval: Qdrant (nomic-embed-text-  │
              │  v1.5, 768-dim) + cross-encoder rerank │
              └───────────────────┬────────────────────┘
                                  │
    ┌─────────────┬───────────────┼───────────────┬──────────────┐
    │  PubMed     │ ClinicalTrials│  OpenTargets  │  FDA Labels  │
    │  abstracts  │  .gov         │  genetics     │  (DailyMed)  │
    │  + PMC full │               │               │              │
    │  text       │               │               │              │
    └─────────────┴───────────────┴───────────────┴──────────────┘
              + OpenAlex · Semantic Scholar · arXiv
              + university OAI-PMH theses (Harvard, Yale, Cambridge, ...)
              + OAPEN open-access books · NCBI Bookshelf (StatPearls, LiverTox)
              + PDFs dropped into data/pdfs/
```

### Fine-Tuning

- **Base model:** `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`
- **Method:** QLoRA via Unsloth — 4-bit quantized base, LoRA rank 16, trained on assistant turns only (`train_on_responses_only`)
- **Training data:**
  - PubMedQA labeled + artificial splits
  - RAFT: synthetic Q/A generated from the corpus (single-source and multi-source structured answers via Kimi)
  - Consult dialogues: multi-turn probe → clarify → assess/plan conversations generated from the corpus via Kimi
- **Versions:** progressive curriculum — v4 (synthesis-heavy), v5 (+consult dialogues, 3072 context), v6 (+all consults, 6144 context, trained on 5060 Ti 16 GB)

### RAG Pipeline

1. **Ingest** (`ingest.py`): pulls from PubMed, ClinicalTrials.gov, OpenTargets, FDA drug labels, OpenAlex, Semantic Scholar, arXiv, CORE, university OAI-PMH repositories, NCBI Bookshelf, OpenStax, OAPEN, and local PDFs. Chunks and embeds with `nomic-ai/nomic-embed-text-v1.5` into Qdrant.
2. **Retrieve** (`rag_query.py`): top-k vector search + cross-encoder rerank, then Llama generates a cited answer.

## Hardware

- **Local development:** NVIDIA RTX 4070 Ti (12 GB) for training and inference; NVIDIA RTX 5060 Ti (16 GB) used for the v6 adapter (6144-token context window needed >12 GB)
- **Cloud (long runs):** one rented H100 via RunPod/Lambda for overnight training runs (`cloud/run_h100.sh`)

## Setup

```bash
# Windows (double-click or terminal)
run.bat setup          # creates .venv, installs torch+cu128, deps, checks GPUs

# Or manually
python -m pip install --user --upgrade uv
python -m uv venv --python 3.12 .venv
python -m uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu128
python -m uv pip install --python .venv\Scripts\python.exe triton-windows
python -m uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

### Environment Variables

Copy `secrets.env.example` to `secrets.env` and fill in:

| Variable | Used by | Purpose |
|---|---|---|
| `MOONSHOT_API_KEY` | `make_consult.py`, `make_raft.py`, `eval_consult.py` | Kimi API for synthetic data generation and consult evaluation judging |
| `CORE_API_KEY` | `ingest.py` | CORE.ac.uk API for open-access full-text retrieval |
| `S2_API_KEY` | `ingest.py` | Semantic Scholar API (optional, faster rate) |
| `ANTHROPIC_API_KEY` | `eval_consult.py` | Alternative LLM judge |
| `OPENAI_API_KEY` | `eval_consult.py` | Alternative LLM judge |
| `DEEPSEEK_API_KEY` | `make_raft.py` | Alternative generation backend |
| `OPENALEX_MAILTO` | `ingest.py` | Email for OpenAlex polite pool (faster) |

## Usage

All steps are launched via `run.bat <step>` (or `run.ps1`). Each step logs to `logs/<step>.log`.

### Build the Corpus

```bash
run.bat corpus                    # batch ingest from queries.json → Qdrant
run.bat ingest "glioblastoma"     # single-topic ingest
run.bat stats                     # show what's in the vector DB
```

### Generate Training Data

```bash
run.bat raft-kimi 3000            # generate RAFT Q/A from corpus via Kimi
run.bat raft-synth 1500           # multi-source structured answers via Kimi
run.bat consult-gen 1500          # generate consult dialogues via Kimi
run.bat consult-eval-gen 100      # held-out evaluation set (different seed)
```

### Train

```bash
run.bat smoke                     # 10-min smoke test
run.bat train-v6                  # full v6 run (consult-tuned, 6144 context)
run.bat train-raft                # RAFT-only training
```

### Query

```bash
run.bat query "your question"           # RAG answer with citations
run.bat query-consult                   # interactive consult mode
run.bat retrieve "your question"        # evidence retrieval only (no LLM)
```

### Evaluate

```bash
run.bat eval-medqa-core           # MedQA/MMLU/MedMCQA, adapter vs base (closed-book)
run.bat eval-medqa                # same + liver RAG slice
run.bat consult-eval              # consult eval on held-out cases, Kimi as judge
```

## Evaluation Results

### Multiple-Choice Benchmarks (closed-book, v6 adapter vs base Llama 3.1 8B)

Sources: [base results](runs/medqa_eval_base.json), [v6 results](runs/medqa_eval_v6-live.json), and [evaluator](eval_medqa.py). The evaluator selects the highest-scoring answer letter from four options, then scores each question as correct or incorrect. These are binary correctness scores, not two-option questions or LLM-judged ratings. The saved outputs below contain no `liver_rag` result.

| Benchmark | v6 Adapter | Base Model | n |
|---|---|---|---|
| MedQA (USMLE-style) | 54.7% | 58.6% | 1,273 |
| MMLU Clinical | 68.5% | 69.4% | 945 |
| MedMCQA | 52.6% | 53.4% | 500 |
| Liver subset | 59.2% | 59.9% | 282 |

The original evaluator includes an approximate 60% USMLE passing anchor. Neither model reaches that reference on MedQA; this benchmark percentage is not an official USMLE pass/fail determination.

MMLU Clinical breakdown (v6 / base):
- Clinical Knowledge: 66.0% / 68.7%
- Professional Medicine: 73.5% / 74.3%
- College Medicine: 64.7% / 65.3%
- Anatomy: 61.5% / 63.0%
- Medical Genetics: 77.0% / 74.0%

### Consult Evaluation (68 held-out cases, Kimi as judge)

Sources: [base](runs/consult_eval_base.json), [v4](runs/consult_eval_lora-adapter-v4-acc71.json), [v5](runs/consult_eval_v5.json), [v6](runs/consult_eval_v6.json), and [evaluator](eval_consult.py). These held-out synthetic dialogues use stored evidence blocks, not a live retrieval benchmark. Kimi judges plan and clarifying-question quality on a **0–5** scale. Probe accuracy and citation counts are deterministic checks. The quality scores are not clinician ratings.

| Metric | v6 Adapter | v5 Adapter | v4 Adapter | Base Model |
|---|---|---|---|---|
| Probe accuracy | 100% | 94.1% | 19.1% | 80.9% |
| Plan quality (0–5, Kimi-judged) | 2.99 | 2.88 | 1.57 | 1.63 |
| ≥3 citations | 75.0% | 77.9% | 42.6% | 64.7% |
| Clarifying Q quality (0–5, Kimi-judged) | 3.60 | 3.56 | n/a | 1.78 |

**Probe accuracy** = matching the reference decision to ask clarifying questions vs. answer directly. The v6 adapter matches this decision in 100% of the held-out cases; the base model in 80.9%.

The probe check detects the `CLARIFYING QUESTIONS` heading and compares it with the reference case type; 100% means matching ask-versus-answer labels, not perfect clinical questions. Clarifying-question quality averages cover 55 judged questions for base and v6, 54 for v5, and none for v4. Plan-quality averages cover all 68 cases. Three citations means three distinct numeric citation markers, not verified citation support.

### Interpretation

Consult-style fine-tuning substantially improved dialogue behavior: the model reliably probes for missing clinical facts before answering, asks higher-quality clarifying questions, and produces better-structured management plans. This came at a cost of 1–4 percentage points of multiple-choice accuracy on MedQA, MMLU Clinical, and MedMCQA. The trade-off is intentional — the consult behavior (probing, structured assessment/plan) is the primary goal and is not measured by closed-book MCQ benchmarks.

## Project Structure

```
config.py                    # shared config: models, paths, prompts, GPU selection
ingest.py                    # corpus builder: PubMed, CT.gov, OpenTargets, FDA, etc. → Qdrant
rag_query.py                 # RAG query engine (single-turn and consult modes)
train_medical_model.py       # QLoRA fine-tuning with Unsloth
make_raft.py                 # RAFT synthetic Q/A generator
make_consult.py              # consult dialogue generator
eval_medqa.py                # MedQA/MMLU/MedMCQA benchmark runner
eval_consult.py              # consult evaluation with LLM judge
inference.py                 # standalone inference helper
check_env.py                 # environment validation
queries.json                 # corpus ingestion spec (PubMed queries, FDA drugs, etc.)
run.bat / run.ps1            # one-click runner for all steps
cloud/run_h100.sh            # cloud GPU training script
cloud/PACK_FOR_CLOUD.bat     # bundle scripts+data for cloud upload
docs/                        # design documents
runs/                        # evaluation output JSONs
secrets.env.example          # template for API keys
```

## License

MIT — see [LICENSE](LICENSE).
