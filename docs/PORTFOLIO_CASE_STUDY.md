# WebHepatology: engineering an evidence-grounded research assistant

[Repository homepage](../README.md) · [Two-slide gallery](SLIDE_GALLERY.md) · [Evaluation outputs](../runs/)

WebHepatology combines biomedical retrieval with QLoRA fine-tuning of Llama 3.1 8B. Its strongest measured improvement is dialogue behavior: the v6 adapter matches ask-versus-answer labels across 68 held-out consult cases and improves Kimi-judged plan quality. Closed-book medical MCQ accuracy falls slightly relative to the base model.

> **Research only.** This project is not medical advice and is not intended for clinical use. Do not use it to make treatment decisions. Always consult a qualified healthcare professional.

![Biomedical sources flow through Qdrant and nomic embeddings to Llama 3.1 8B with QLoRA and a cited research answer; project scale is owner-reported.](assets/hep_pipeline.webp)

## The engineering problem

A biomedical research question needs more than a fluent answer. It needs relevant source excerpts, explicit gaps, and a distinction between evidence and speculation. Multi-turn questions also require a decision about whether enough information is present to answer.

The repository implements two research interfaces. Single-turn RAG produces a hypothesis, mechanism, supporting evidence, gaps, and confidence. Consult mode can ask clarifying questions before producing a structured assessment and plan. Neither interface is a deployed clinical service.

## From sources to a cited answer

| Stage | Repository implementation | Engineering role |
|---|---|---|
| Ingestion | [`ingest.py`](../ingest.py), [`queries.json`](../queries.json) | Collect biomedical literature, trial records, target evidence, drug labels, and local PDFs |
| Indexing | Qdrant with `nomic-ai/nomic-embed-text-v1.5` | Embed source chunks into 768-dimensional vectors |
| Retrieval | [`rag_query.py`](../rag_query.py) | Vector search followed by cross-encoder reranking |
| Training data | [`make_raft.py`](../make_raft.py), [`make_consult.py`](../make_consult.py) | Generate corpus-grounded RAFT examples and multi-turn synthetic dialogues |
| Adaptation | [`train_medical_model.py`](../train_medical_model.py) | QLoRA through Unsloth on a four-bit Llama 3.1 8B base, rank 16, assistant-turn training |
| Evaluation | [`eval_medqa.py`](../eval_medqa.py), [`eval_consult.py`](../eval_consult.py) | Measure closed-book knowledge separately from evidence-conditioned dialogue behavior |

The [homepage architecture](../README.md#architecture) documents sources including PubMed/PMC, ClinicalTrials.gov, OpenTargets, and FDA labels. The visual network above represents retrieval; the separate structured knowledge-graph layer remains a [proposal, not a built feature](STRUCTURED_EVIDENCE_PLAN.md).

## Adapter iteration under local GPU constraints

The owner reports **six QLoRA adapter iterations** and **20,000+ indexed chunks**. The public README describes a progressive curriculum: v4 emphasizes synthesis, v5 adds consult dialogues at a 3,072-token context, and v6 extends consult training to a 6,144-token context. Public consult summaries compare v4, v5, v6, and the base model.

Local development used an RTX 4070 Ti with 12 GB VRAM. The README records an RTX 5060 Ti with 16 GB for v6 because its longer context exceeded the smaller card's capacity. A cloud H100 training launcher is also included; its presence is not a performance benchmark.

Training combines PubMedQA with synthetic single-source and multi-source RAFT answers and consult dialogues. PubMedQA evaluation support in the trainer scores generated yes/no/maybe decisions on held-out expert-labeled items. It is distinct from both the four-option MCQ suite and the consult evaluation below. The repository does not publish a separate PubMedQA aggregate score in the tracked evaluation summaries, so none is claimed here.

## Held-out consult results

The consult evaluator uses 68 held-out synthetic dialogues generated with a different seed and their stored evidence blocks. It does not run live Qdrant retrieval during this evaluation. Kimi grades plan and clarifying-question quality against reference dialogues on a **0–5** scale.

| Metric | Base | v4 | v5 | v6 | Scoring method |
|---|---|---|---|---|---|
| Probe accuracy | 80.9% | 19.1% | 94.1% | 100% | Deterministic ask-versus-answer label match |
| Plan quality | 1.63 | 1.57 | 2.88 | 2.99 | Kimi-judged mean, 0–5; 68 plans per model |
| Clarifying-question quality | 1.78 | n/a | 3.56 | 3.60 | Kimi-judged mean, 0–5; eligible probe cases only |
| At least three citations | 64.7% | 42.6% | 77.9% | 75.0% | Count of distinct numeric citation markers |

Sources: [base](../runs/consult_eval_base.json), [v4](../runs/consult_eval_lora-adapter-v4-acc71.json), [v5](../runs/consult_eval_v5.json), [v6](../runs/consult_eval_v6.json).

Probe detection checks for a `CLARIFYING QUESTIONS` heading and compares it with the reference case type. The v6 result means all ask-versus-answer labels matched, not that every question was clinically correct. Clarifying-quality means cover 55 judged questions for base and v6, 54 for v5, and none for v4.

The same summaries report a mean heuristic unsupported-claim count of 0.94 for base and 3.00 for v6. This check flags numbers and drug names absent from the supplied evidence and case text. It is not a validated factuality score, but it exposes a limitation alongside the improved plan ratings. Citation-marker counts also do not establish citation accuracy.

## Closed-book multiple-choice results

The MCQ evaluator chooses among four answer letters using next-token scores, without retrieval or free-text judging. Each selected answer is scored as **correct or incorrect**: binary correctness, not a two-option exam. These accuracy percentages are separate from the LLM-judged consult quality ratings.

| Benchmark | Questions | Base | v6 | v6 change |
|---|---|---|---|---|
| MedQA test | 1,273 | 58.6% | 54.7% | −3.9 percentage points |
| MMLU Clinical, five subjects | 945 | 69.4% | 68.5% | −0.9 percentage points |
| MedMCQA validation sample | 500 | 53.4% | 52.6% | −0.8 percentage points |
| Liver-focused slice | 282 | 59.9% | 59.2% | −0.7 percentage points |

Sources: [base MCQ output](../runs/medqa_eval_base.json), [v6 MCQ output](../runs/medqa_eval_v6-live.json), [scoring implementation](../eval_medqa.py).

MMLU Clinical covers clinical knowledge, professional medicine, college medicine, anatomy, and medical genetics. MedMCQA uses a seeded random validation sample. The liver slice filters question and option text across the source datasets and includes MedMCQA liver items beyond the random 500; it is not an independent fourth benchmark. The saved outputs contain no `liver_rag` score.

## What the results teach

The curriculum improves the targeted dialogue measures while reducing general MCQ accuracy. Keeping both evaluations visible makes that trade-off inspectable. A stronger consult rating does not erase unsupported claims, and a source citation does not prove that an answer follows the source.

The engineering work spans ingestion, retrieval, synthetic data, memory-constrained training, and evaluation design. The next research priorities are citation faithfulness, unsupported-claim reduction, independent expert review, and a reproducible held-out data package. The [structured evidence plan](STRUCTURED_EVIDENCE_PLAN.md) and [dataset survey](HF_DATASETS_SURVEY.md) document further directions, not completed implementations.

## Evidence and reproducibility

The public repository supports the architecture, training method, v4–v6 curriculum, evaluator definitions, and aggregate results linked above. The corpus count and total of six iterations are owner-reported project facts; the tracked files do not include a corpus snapshot or full run summaries for all six iterations.

The consult evaluation data, adapter weights, live vector database, and per-case judge outputs are not included among the tracked files reviewed for this case study. The published aggregates are historical repository results, not newly rerun evaluations or independent clinical validation. PubMedQA belongs to the training and evaluation workflow, but a comparable published aggregate is not supplied.

For environment setup and all corpus, training, query, and evaluation commands, use the [original setup instructions](../README.md#setup) and [usage instructions](../README.md#usage).
