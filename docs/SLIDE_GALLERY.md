# WebHepatology slide gallery

[Repository homepage](../README.md) · [Detailed case study](PORTFOLIO_CASE_STUDY.md) · [Full evaluation tables](../README.md#evaluation-results)

Two slides show how WebHepatology retrieves evidence and what changed after consult-style tuning. Each slide includes a text summary and links to the underlying results.

> **Research only.** Not medical advice and not intended for clinical use. Do not use this system to make treatment decisions. Always consult a qualified healthcare professional.

## Cover — evidence-grounded biomedical AI

**WebHepatology · Llama 3.1 8B + QLoRA + biomedical retrieval**

From a corpus of research evidence to cited answers and multi-turn dialogue. This short deck follows the pipeline, then compares gains in held-out consult behavior with losses in closed-book MCQ accuracy.

[Pipeline](#1-from-evidence-to-a-cited-answer) · [Results](#2-better-consults-lower-mcq-accuracy) · [Takeaway](#takeaway--measure-the-target-behavior-and-the-trade-off)

## 1. From evidence to a cited answer

[![WebHepatology pipeline: PubMed, ClinicalTrials.gov, OpenTargets and FDA labels feed Qdrant with nomic embeddings, then Llama 3.1 8B with QLoRA produces a cited research answer. The slide reports 20,000-plus indexed chunks and six adapter iterations.](assets/hep_pipeline.webp)](assets/hep_pipeline.webp)

[Open pipeline slide at full resolution](assets/hep_pipeline.webp)

**Slide transcript:** Biomedical sources → Qdrant + nomic embeddings → Llama 3.1 8B + QLoRA → cited research answer. Project scale: 20,000+ indexed chunks; six adapter iterations.

**Evidence note:** Corpus size and the total iteration count are owner-reported. The [README](../README.md#architecture) documents ingestion, retrieval, and QLoRA; public results cover v4–v6 comparisons. The illustrated network is a retrieval concept, not a claim that the [proposed structured knowledge graph](STRUCTURED_EVIDENCE_PLAN.md) has been built.

## 2. Better consults, lower MCQ accuracy

[![Results comparison: base versus v6 has probe accuracy 80.9 versus 100 percent, plan quality 1.63 versus 2.99 out of five, and closed-book MedQA accuracy 58.6 versus 54.7 percent. Consult evaluation uses 68 held-out cases and an LLM judge; MedQA has 1,273 questions.](assets/hep_results.webp)](assets/hep_results.webp)

[Open results slide at full resolution](assets/hep_results.webp)

| Slide metric | Base Llama | v6 adapter | Evaluation type |
|---|---|---|---|
| Probe accuracy | 80.9% | 100% | Deterministic ask-versus-answer label match, 68 held-out consult cases |
| Plan quality | 1.63 / 5 | 2.99 / 5 | Kimi-judged mean on a 0–5 scale, 68 held-out consult cases |
| Closed-book MedQA | 58.6% | 54.7% | Binary correct/incorrect accuracy on four-option answers, 1,273 questions |

**How to read the slide:** The consult cases are synthetic held-out dialogues with stored evidence blocks. Kimi judges quality; probe accuracy is computed separately from a heading-based behavior check. These are not clinician ratings. Closed-book MedQA uses answer-letter scores with no retrieval and no LLM judge. MMLU Clinical and MedMCQA were also evaluated, with their results preserved on the homepage.

**Limitations:** The 100% probe result means matching reference ask-versus-answer labels, not perfect clinical reasoning. The v6 mean plan rating is 2.99 on a 0–5 scale. Improved dialogue ratings coexist with lower MCQ accuracy and a higher heuristic unsupported-claim count; see the [case study](PORTFOLIO_CASE_STUDY.md#held-out-consult-results) for that limitation.

Sources: [base consult results](../runs/consult_eval_base.json), [v6 consult results](../runs/consult_eval_v6.json), [base MCQ results](../runs/medqa_eval_base.json), [v6 MCQ results](../runs/medqa_eval_v6-live.json), [consult evaluator](../eval_consult.py), [MCQ evaluator](../eval_medqa.py).

## Takeaway — measure the target behavior and the trade-off

WebHepatology demonstrates an end-to-end research workflow: biomedical ingestion, reranked retrieval, synthetic training data, and memory-constrained adapter tuning. The v6 curriculum improves measured consult behavior while slightly reducing MCQ knowledge scores.

The next research work is citation faithfulness, unsupported-claim reduction, and independent expert evaluation. The published results describe a research prototype, not clinical validation.

[Continue to the case study](PORTFOLIO_CASE_STUDY.md) · [Return to setup and usage](../README.md#setup)
