# HF Dataset Survey — Biomedical RAG + QLoRA (hepatology / gut-liver / PK focus)

*MedModel · 2026-09-07 · subagent research; repo ids verified live via the Hugging Face MCP tools unless marked **[unverified]** / **[not on HF]**.*

## Executive summary — top 10 picks (priority order)

| # | Dataset | Why |
|---|---|---|
| 1 | `MedRAG/pubmed` | 23.9M title+abstract snippets with PMID; drop-in Qdrant corpus and the exact corpus MIRAGE uses. No license stated (PubMed abstracts = NLM terms; fine for local use). |
| 2 | `TsinghuaC3I/UltraMedical` + `UltraMedical-Preference` | 410K MIT-licensed SFT (incl. PubMedQA/MedQuAD/textbook QA) plus ~110K GPT-4-ranked preference pairs — the only large, cleanly licensed medical DPO set. |
| 3 | `galileo-ai/ragbench` (configs `pubmedqa`, `covidqa`) | Only ready-made RAG faithfulness set with retrieved docs + sentence-level support labels + adherence scores; CC BY 4.0. Direct template for the citation/faithfulness eval and DPO negatives. |
| 4 | `lukaskim/ChEMBL-36` | ChEMBL 36 as parquet: 2.4M molecules, 15K targets w/ UniProt accession, 1–5M pChEMBL compound→target pairs. CC BY-SA 4.0. Backbone of the drug→target KG layer. |
| 5 | `epfl-llm/guidelines` | 37K clinical practice guidelines (NICE, WHO, CDC, CMA, PubMed CPGs, WikiDoc) with clean text + URL; top of the evidence pyramid for "what has evidence for X". |
| 6 | `UCSC-VLAA/MedReason` | 32.7K QA pairs with PrimeKG-grounded reasoning chains (Apache 2.0) — best template for "mechanism + evidence" reasoning traces in SFT. |
| 7 | `bigbio/evidence_inference` | RCT articles with (intervention, comparator, outcome) → increased/decreased/no-effect + evidence spans (MIT). Nearly identical to the target task shape. |
| 8 | `opentargets/clinical_evidence` | Official OpenTargets org: 2.8M rows target→disease→NCT id with phase/stop-reason/genetic support; Apache 2.0. Cheap KG edge source. |
| 9 | `openlifescienceai/Med-HALT` + `openai/healthbench` | Hallucination eval (fake-citation IR tasks, "none of the above" reasoning) + physician-rubric open-ended eval (MIT). |
| 10 | `HiTZ/MedExpQA` | Exam QA with gold expert explanations *and* pre-retrieved MedCorp RAG snippets per item (CC BY 4.0); small but the closest thing to a MIRAGE-style eval on HF. |

Note: **MIRAGE (MedRAG benchmark) is not on HF** — `MedRAG/MIRAGE` does not exist; it lives at github.com/Teddy-XiongGZ/MIRAGE (`benchmark.json`, 7,663 Qs from MMLU-Med/MedQA/MedMCQA/PubMedQA*/BioASQ-Y/N). `nthakur/mirage-bench` is an unrelated multilingual RAG benchmark.

---

## 1. Instruction / QA fine-tuning

| Repo | Size | Fields | License | Quality / issues | Use here | Score |
|---|---|---|---|---|---|---|
| [qiaojin/PubMedQA](https://hf.co/datasets/qiaojin/PubMedQA) | 1K labeled / 211K artificial / 61K unlabeled | question, context (abstract sections), long_answer, final_decision | MIT | Already used. pqa_artificial labels are heuristic (title→yes/no); ~7% noisy. | SFT (done) | 5 |
| [TsinghuaC3I/UltraMedical](https://hf.co/datasets/TsinghuaC3I/UltraMedical) | 409.6K rows, 581 MB | id, type, conversations (ShareGPT), answer, score | MIT | Mix of exam MCQ, MedQA-Evol, TextBookQA, PubMedQA, ChatDoctor, MedQuAD, WikiInstruct. GPT-4 generated answers; filter `type` to drop ChatDoctor subset. | SFT — filter to PubMedQA/TextBookQA/WikiInstruct types | 4 |
| [FreedomIntelligence/medical-o1-reasoning-SFT](https://hf.co/datasets/FreedomIntelligence/medical-o1-reasoning-SFT) | 19.7K en (24.9K en_mix) | Question, Complex_CoT, Response | Apache 2.0 | GPT-4o CoT verified against MedQA/MedMCQA answers; exam-flavoured, not citation-grounded. | SFT (reasoning style); pairs with `Medical-R1-Distill-Data` (22K, Apache 2.0) | 3 |
| [UCSC-VLAA/MedReason](https://hf.co/datasets/UCSC-VLAA/MedReason) | 32.7K, 53 MB | dataset_name, question, answer, reasoning, options | Apache 2.0 | Reasoning chains built from PrimeKG paths — factual, mechanism-oriented. | SFT; RAFT seed format for "mechanism" field | 4 |
| [openlifescienceai/medmcqa](https://hf.co/datasets/openlifescienceai/medmcqa) | 194K train / 4.2K val / 6.2K test | question, opa–opd, cop, exp, subject_name, topic_name | Apache 2.0 | `exp` short/noisy; test labels withheld → use val. Filter `subject_name` in {Medicine, Pharmacology, Biochemistry}. | SFT (small slice) + eval | 3 |
| [GBaker/MedQA-USMLE-4-options](https://hf.co/datasets/GBaker/MedQA-USMLE-4-options) | 10.2K / 1.27K / 1.27K | question, options{A-D}, answer, answer_idx | CC BY 4.0 | Clean. | Eval mainly; small SFT | 3 |
| [HPAI-BSC/MedQA-Mixtral-CoT](https://hf.co/datasets/HPAI-BSC/MedQA-Mixtral-CoT) | ~10K | MedQA train + Mixtral CoT | Apache 2.0 | Synthetic CoT. | SFT filler | 2 |
| [lavita/MedQuAD](https://hf.co/datasets/lavita/MedQuAD) | ~16K with answers | question, answer, source, umls_cui, question_type | Not stated (original CC BY 4.0) | MedlinePlus/ADAM/GARD answers removed; NIDDK/NHLBI/NCI remain. | SFT (patient phrasing); NIDDK liver items | 3 |
| [truehealth/medicationqa](https://hf.co/datasets/truehealth/medicationqa) / [truehealth/liveqa](https://hf.co/datasets/truehealth/liveqa) | 690 / 635 | question, focus, answer | Not stated | Tiny, drug-focused. | SFT / eval sanity | 2 |
| [medalpaca/medical_meadow_wikidoc](https://hf.co/datasets/medalpaca/medical_meadow_wikidoc) | ~10K QA | instruction, input, output | CC BY-SA 3.0 (WikiDoc) | Already covered by epfl-llm/guidelines. `medical_meadow_pubmed_causal` (2.4K) useful for evidence-strength labelling. | Low-priority | 2 |
| [lavita/ChatDoctor-HealthCareMagic-100k](https://hf.co/datasets/lavita/ChatDoctor-HealthCareMagic-100k) | 112K | input, output | Not stated | Forum dialogues, no evidence — skip. | — | 1 |
| [Eladio/emrqa-msquad](https://hf.co/datasets/Eladio/emrqa-msquad) | 131K / 32.7K | SQuAD | i2b2 DUA upstream | Off-task; license risk. | Skip | 1 |
| [rag-datasets/rag-mini-bioasq](https://hf.co/datasets/rag-datasets/rag-mini-bioasq) | 4.7K QA + 40K passages | question, answer, relevant_passage_ids; corpus | CC BY 2.5 | Cleanest redistributable BioASQ slice. `bigbio/bioasq_task_b` needs BioASQ registration. | Retrieval-eval + RAFT seed | 4 |
| [galileo-ai/ragbench](https://hf.co/datasets/galileo-ai/ragbench) | pubmedqa/covidqa ~1–2K each | question, documents, response, sentence_support_information, adherence_score | CC BY 4.0 | Schema is exactly the "cite-and-be-faithful" target. | Faithfulness SFT + DPO negatives + eval | 4 |
| [axiong/pmc_llama_instructions](https://hf.co/datasets/axiong/pmc_llama_instructions) | ~514K | instruction, input, output | OpenRAIL | Redundant concat. | Skip | 2 |
| [Henrychur/MedS-Ins](https://hf.co/datasets/Henrychur/MedS-Ins) | 13.5M, 122 tasks | task JSON | Not stated | Mixed licenses inside — pick tasks (PICO extraction). | Optional | 2 |

**BigBIO configs worth pulling** (`bigbio/<name>`): `evidence_inference` (MIT, score 5); `bc5cdr` (BioCreative research terms; chemical–disease relations, score 4); `chemprot` (chemical–protein relations, score 4); `ddi_corpus` (**CC BY-NC**, score 3); `biored` (license unknown, score 3); `pubmed_qa` (MIT, same as qiaojin).

## 2. Corpus / retrieval text

| Repo | Size | License | Notes | Use | Score |
|---|---|---|---|---|---|
| [MedRAG/pubmed](https://hf.co/datasets/MedRAG/pubmed) | ~23.9M snippets (~25–30 GB) | None stated (NLM terms) | Early-2024 snapshot. Filter to hepatology/GI/pharmacology before embedding (full set ≈ 70 GB of vectors). | Retrieval corpus (base) | 5 |
| [ncbi/pubmed](https://hf.co/datasets/ncbi/pubmed) | ~36M citations | NLM terms | Full MEDLINE incl. MeSH/pub types; loading script; huge. | Only for offline MeSH filtering | 3 |
| [MedRAG/textbooks](https://hf.co/datasets/MedRAG/textbooks) | 125,847 chunks | **No license; 18 copyrighted USMLE textbooks** | Private research use only; never redistribute. | Pharmacology/physiology background (private collection) | 3 |
| [MedRAG/statpearls](https://hf.co/datasets/MedRAG/statpearls) | 0 rows | — | Intentionally empty; we already ingest StatPearls from Bookshelf. | Skip | 1 |
| [MedRAG/wikipedia](https://hf.co/datasets/MedRAG/wikipedia) | ~29.9M chunks | CC BY-SA 4.0 | Whole Wikipedia, unfiltered. | Low | 2 |
| [epfl-llm/guidelines](https://hf.co/datasets/epfl-llm/guidelines) | 37K docs | CC-derived; redistributable 9 of 17 sources | 33K are WikiDoc; NICE/WHO/CDC/PubMed CPG subset (~4K) is gold. Cutoff Aug 2023 (pre-resmetirom). | Guideline tier of the corpus | 4 |
| [TomTBT/pmc_open_access_xml](https://hf.co/datasets/TomTBT/pmc_open_access_xml) | ~3.4M articles | per-article CC | Pre-parsed PMC OA; lags current PMC. | Optional bulk | 3 |
| [allenai/peS2o](https://hf.co/datasets/allenai/peS2o) | ~40M papers | ODC-BY | 100+ GB; redundant with S2/OpenAlex pulls. | Skip | 2 |
| [louisbrulenaudet/clinical-trials](https://hf.co/datasets/louisbrulenaudet/clinical-trials) | ~500K trials | Apache 2.0 | Mid-2025 CT.gov snapshot with embeddings; we pull live. | Optional bootstrap | 2 |
| [Parexel/clinical-trials-protocols](https://hf.co/datasets/Parexel/clinical-trials-protocols) | 10K–100K | none | Avoid. | Skip | 1 |
| [Oduwo/drug_label_approved_openfda](https://hf.co/datasets/Oduwo/drug_label_approved_openfda) | 10K–100K | Apache 2.0 | LLM-generated QA over labels; we have raw openFDA. | Skip | 1 |
| [jablonkagroup/drug_induced_liver_injury](https://hf.co/datasets/jablonkagroup/drug_induced_liver_injury) | ~1K compounds | CC BY 4.0 | FDA DILIrank labels; pairs with LiverTox. | KG attribute (hepatotoxicity) | 3 |

## 3. Chemistry / drug–target structured data

| Repo | Size | License | Notes | Use | Score |
|---|---|---|---|---|---|
| [lukaskim/ChEMBL-36](https://hf.co/datasets/lukaskim/ChEMBL-36) | 2.4M molecules; 15K targets; 1–5M pairs | CC BY-SA 4.0 | Parquet from ChEMBL 36 SQLite (July 2026); pairs pre-filtered to '=' nM with pChEMBL. Missing mechanism_of_action & drug_indication → pull from ChEMBL FTP. | KG: compound→target edges + approval status | 5 |
| [opentargets/clinical_evidence](https://hf.co/datasets/opentargets/clinical_evidence) | 2.8M rows, 49 MB | Apache 2.0 | target→disease→NCT with phase, status, why_stopped, L2G genetic support. Companion `opentargets/clinical_trial_reason_to_stop`. | KG: target→disease→trial edges; "gaps" field | 4 |
| [ibm-research/otter_primekg](https://hf.co/datasets/ibm-research/otter_primekg) | 12.76M triples | MIT wrapper (PrimeKG CC0; DrugBank text inside CC BY-NC) | Easiest HF route to PrimeKG (`mims-harvard/PrimeKG` is on Dataverse, not HF). | KG seed (indications/contraindications, drug–protein) | 4 |
| [ibm-research/otter_uniprot_bindingdb_chembl](https://hf.co/datasets/ibm-research/otter_uniprot_bindingdb_chembl) | 6.2M triples | MIT wrapper (BindingDB CC BY) | UniProt function text + BindingDB + ChEMBL; raw dump. | KG (protein function text) | 3 |
| [dwb2023/hetionet-edges](https://hf.co/datasets/dwb2023/hetionet-edges) + `-nodes` | 2.25M edges / 47K nodes | CC BY 4.0 (Hetionet CC0) | 2017 vintage; fine for pathway/side-effect edges. | KG (secondary) | 3 |
| [Tassy24/K-Paths-inductive-reasoning-drugbank](https://hf.co/datasets/Tassy24/K-Paths-inductive-reasoning-drugbank) | 99K / 32K | Apache 2.0 but DrugBank descriptions (CC BY-NC taint) | 86 DDI relation labels incl. CYP-mediated PK; path-grounded prompts. | SFT template for DDI/PK reasoning | 3 |
| [scikit-fingerprints/TDC_*](https://hf.co/datasets/scikit-fingerprints/TDC_cyp3a4_veith) | e.g. cyp3a4 12.3K; cyp2d6; cyp2c9; herg; caco2; ames; DILI | CC BY 4.0 | Cleanest TDC mirror. Also `scikit-fingerprints/MoleculeNet_*`. | KG attributes (CYP inhibition, permeability, hepatotoxicity) | 3 |
| [alimotahharynia/approved_drug_target](https://hf.co/datasets/alimotahharynia/approved_drug_target) | 9.4K pairs | **CC BY-NC 4.0** | ChEMBL covers it. | Skip | 2 |
| [zjunlp/Mol-Instructions](https://hf.co/datasets/zjunlp/Mol-Instructions) / [osunlp/SMolInstruct](https://hf.co/datasets/osunlp/SMolInstruct) | 2M+ / 3.3M | CC BY 4.0 | SMILES↔text chemistry-LM tasks; off-task except protein-function slice. | Optional tiny slice | 2 |
| DrugBank mirrors (`agenticx/DrugBank`, `Oduwo/drugbank-clean`, `SkyHuReal/DrugBank-Alpaca`) | varies | **violate DrugBank license** | Do not ingest. | Skip | 1 |
| [eve-bio/drug-target-activity](https://hf.co/datasets/eve-bio/drug-target-activity) | 100K–1M | CC BY-NC-SA, gated | High-quality approved-drug screen; NC. | Research-only | 2 |
| PubChem / ZINC dumps | 100M+ | public domain | Too large, structure-only; use PUG-REST for name↔CID. | Skip | 1 |
| **[not on HF]** DRKG, BioKG, TDC canonical, `mims-harvard/PrimeKG` | — | — | Get from source (DRKG: S3; PrimeKG: Dataverse; TDC: `pip install PyTDC`). | — | — |

## 4. Evaluation benchmarks

| Repo | Size | License | Notes | Score |
|---|---|---|---|---|
| MIRAGE **[not on HF]** — github.com/Teddy-XiongGZ/MIRAGE | 7,663 Qs | MIT (code) | Standard medical RAG benchmark; run with our retriever over MedRAG/pubmed for comparable numbers. | 5 |
| [cais/mmlu](https://hf.co/datasets/cais/mmlu) | 6 medical subsets ≈1.1K | MIT | anatomy, clinical_knowledge, college_biology, college_medicine, medical_genetics, professional_medicine. | 4 |
| [GBaker/MedQA-USMLE-4-options](https://hf.co/datasets/GBaker/MedQA-USMLE-4-options) test | 1,273 | CC BY 4.0 | Standard. | 4 |
| [openlifescienceai/medmcqa](https://hf.co/datasets/openlifescienceai/medmcqa) val | 4,183 | Apache 2.0 | Use val. | 3 |
| [qiaojin/PubMedQA](https://hf.co/datasets/qiaojin/PubMedQA) test 500 | 500 | MIT | **Contaminated if all 1K labeled were used for SFT** — hold out the official 500-test split. | 4 |
| [openai/healthbench](https://hf.co/datasets/openai/healthbench) / [openai/healthbench-professional](https://hf.co/datasets/openai/healthbench-professional) | 5,000 / ~700 | MIT | Rubric grading needs a judge; filter gastro/hepatology/pharmacology. | 4 |
| [HiTZ/MedExpQA](https://hf.co/datasets/HiTZ/MedExpQA) | 622 en | CC BY 4.0 | Gold explanations + bundled RAG snippets. | 3 |
| [HPAI-BSC/CareQA](https://hf.co/datasets/HPAI-BSC/CareQA) | 5,621 MCQ + 2,769 open | Apache 2.0 | Spanish MIR/FIR 2020-24; less contamination. | 3 |
| [openlifescienceai/Med-HALT](https://hf.co/datasets/openlifescienceai/Med-HALT) | 59K | Apache 2.0 | IR tasks test citation fabrication (fake PMIDs/titles). | 4 |
| [Henrychur/MedS-Bench](https://hf.co/datasets/Henrychur/MedS-Bench) | 28 datasets | Not stated | Beyond-MCQ tasks. | 2 |
| [BioMistral/BioInstructQA](https://hf.co/datasets/BioMistral/BioInstructQA) | bundle | Apache 2.0 | Convenience. | 2 |
| [ncbi/MedCalc-Bench-v1.0](https://hf.co/datasets/ncbi/MedCalc-Bench-v1.0) | 10K+ | CC BY 4.0, gated | MELD, Child-Pugh, FIB-4 calculators — only hepatology-adjacent numeric eval found. | 3 |
| Hepatology-specific eval | — | — | **None on HF.** Build our own: PubMedQA/BioASQ items filtered by liver MeSH terms + HealthBench-professional gastro items + MedMCQA Medicine topics. | — |

## 5. Preference / DPO / hallucination

| Repo | Size | License | Notes | Use | Score |
|---|---|---|---|---|---|
| [TsinghuaC3I/UltraMedical-Preference](https://hf.co/datasets/TsinghuaC3I/UltraMedical-Preference) | ~110K / 2.2K / 777 human | MIT | 8-model completions ranked by GPT-4 (binarise); 777-item expert test = "Medical RewardBench". | DPO (main) | 4 |
| [galileo-ai/ragbench](https://hf.co/datasets/galileo-ai/ragbench) pubmedqa/covidqa | ~3K | CC BY 4.0 | Build (context, faithful, unfaithful) pairs from adherence labels. | DPO for citation faithfulness | 4 |
| [openlifescienceai/Med-HALT](https://hf.co/datasets/openlifescienceai/Med-HALT) | 59K | Apache 2.0 | `reasoning_fake` + IR tasks → "should abstain" negatives. | DPO negatives + eval | 3 |
| [zjunlp/FactCHD](https://hf.co/datasets/zjunlp/FactCHD) | 10K–100K | MIT | General-domain with a health slice. | Hallucination-detector eval | 2 |
| [cmalaviya/expertqa](https://hf.co/datasets/cmalaviya/expertqa) (+ `katielink/expertqa_medical`) | 2,177 | MIT | Per-claim attribution/factuality judgments. | Citation-faithfulness eval; few-shot | 3 |
| [allenai/scifact](https://hf.co/datasets/allenai/scifact) | 1.4K claims / 5K abstracts | **CC BY-NC 2.0** | SUPPORT/REFUTE/NEI with rationale sentences. | Verifier eval (research use) | 3 |
| [bigbio/evidence_inference](https://hf.co/datasets/bigbio/evidence_inference) | 10K–100K | MIT | Convert to direction-flip DPO pairs (increased vs no effect). | DPO + SFT | 4 |
| Misc "medical-dpo" repos | 5K–50K | mostly unstated | Synthetic from ChatDoctor prompts; no provenance. | Skip | 1 |

---

## Recommended ingestion order

1. **Retrieval corpus:** `MedRAG/pubmed` → filter to hepatology/GI/pharmacology (regex on title/abstract, or join PMIDs against the MeSH-tagged pulls we already have) → Qdrant. Add `epfl-llm/guidelines` (exclude `source == wikidoc` initially) as a separate "guideline" collection with a higher rerank prior. Keep `MedRAG/textbooks` in a private collection for pharmacology background.
2. **KG layer:** `lukaskim/ChEMBL-36` (filter `confidence_score >= 7`, `max_phase >= 2`) + `opentargets/clinical_evidence` + `ibm-research/otter_primekg` + `dwb2023/hetionet-*`. Join on UniProt accession / Ensembl / EFO; add `scikit-fingerprints/TDC_cyp*` and `jablonkagroup/drug_induced_liver_injury` as compound attributes for PK/hepatotoxicity fields. (Maps onto `docs/STRUCTURED_EVIDENCE_PLAN.md` phase A/B.)
3. **SFT v2:** our RAFT set + `UltraMedical` (types PubMedQA/TextBookQA/WikiInstruct, ~50K) + `MedReason` (32.7K) + `bigbio/evidence_inference` reformatted to our answer schema + `rag-mini-bioasq` (with passages as RAFT context) + a small `medical-o1-reasoning-SFT` slice. Fits QLoRA r=16 on 12 GB at seq 2K–4K.
4. **Preference stage:** `UltraMedical-Preference` (binarised, ~30K sampled) + faithfulness pairs mined from `ragbench` + evidence_inference direction-flip negatives + Med-HALT abstention negatives.
5. **Eval suite:** MIRAGE (GitHub) over our retriever; PubMedQA 500-test; MMLU-med; MedQA test; HealthBench-professional (gastro/hep/pharm filter); Med-HALT IR; MedExpQA-en with/without its bundled snippets; our own hepatology set.

## What to skip and why

- **`MedRAG/MIRAGE`, `mims-harvard/PrimeKG`, DRKG, BioKG, TDC canonical, DrugBank** — not on HF; pull from source (DrugBank: license forbids the HF mirrors that exist).
- **DrugBank mirrors** — redistribution violates DrugBank CC BY-NC; K-Paths inherits the taint in its `drug_desc` fields.
- **ChatDoctor/HealthCareMagic** and everything built on it — forum answers, no evidence, wrong register.
- **emrQA / MIMIC-derived** (`Eladio/emrqa-msquad`, `bigbio/mednli`, n2c2) — DUA upstream, off-task.
- **`allenai/peS2o`, `ncbi/pubmed`, `MedRAG/wikipedia`, PubChem dumps** — too large and redundant with streamed sources.
- **`Parexel/clinical-trials-protocols`, `bisectgroup/ChEMBL`, `keivalya/MedQuad*`, generic "medical-dpo-*"** — no license or provenance.
- **`MedRAG/statpearls`** — empty by design; StatPearls already comes from Bookshelf.
- **NC-licensed sets** (`allenai/scifact`, `bigbio/ddi_corpus`, `eve-bio/drug-target-activity`, `alimotahharynia/*`) — personal research/eval only; keep out of anything redistributed.
