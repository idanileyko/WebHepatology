# Structured Evidence Layer — plan (instead of a separate "chemist model")

*MedModel · 2026-09-07 · status: proposal, not built*

## 1. Recommendation in one paragraph

Do not fine-tune a second LLM on ClinicalTrials.gov, DrugBank, ChEMBL, OpenTargets or UniProt. Those sources are tables of identifiers, potencies, evidence scores and interaction pairs — the kind of data a language model memorizes badly and then reproduces with invented numbers (the same failure mode we already saw when the PubMedQA-only adapter fabricated a trial). Put them in a local knowledge graph instead, query it deterministically for the disease → target → compound → trial chain, and hand that chain to the *existing* answer model as a cited evidence block alongside the literature chunks. One model, two kinds of evidence. The graph is what turns "is there a compound for liver failure?" from a search-and-summarize task into a real repurposing query that can also surface compounds nobody has tried in that indication yet.

## 2. Sources, what each contributes, licensing

| Source | Contributes | Access | License / caveat |
|---|---|---|---|
| OpenTargets | disease → target associations with per-datatype evidence scores; target → known drugs with phase | GraphQL (already wired in `ingest.py`) or parquet dump | CC0 |
| ChEMBL | compound ↔ target bioactivities (IC50/Ki/EC50, pChEMBL), mechanism of action, max clinical phase, indications, SMILES | SQLite release (`chembl_XX_sqlite.tar.gz`, ~4–5 GB) — no Postgres needed | CC BY-SA 3.0 |
| UniProt | target function text, subcellular location, tissue expression, disease involvement | REST (`rest.uniprot.org`, JSON) | CC BY 4.0 |
| ClinicalTrials.gov | trials per compound/condition, phase, status, results sections, arms | v2 REST (already wired) | public domain |
| DrugBank | mechanism, targets, PK, interactions, ADMET narrative | XML export, needs approved license | **Free tier is academic / non-commercial only.** CorpAudit use = paid license. Treat as optional; ChEMBL + openFDA labels cover most of it. |
| openFDA labels | indications, contraindications, hepatic-impairment dosing, warnings | REST (already wired) | public domain |

Everything except DrugBank is free for commercial use. ChEMBL's share-alike clause applies to redistributing derived *databases*, not to answers produced from it.

## 3. Architecture

```
question ──► disease resolver (OpenTargets EFO id, synonyms, MeSH)
                │
                ▼
      OpenTargets: top-N targets by overall score
      (genetic, literature, animal model, known-drug datatypes kept separately)
                │
                ▼
      ChEMBL: compounds with pChEMBL ≥ 6 at those targets
      + mechanism_of_action + max_phase + approved indications
                │
                ├──► UniProt: one-paragraph function text per target
                ├──► ClinicalTrials.gov: trials for compound × condition (any status)
                └──► openFDA: label sections for approved compounds
                │
                ▼
      STRUCTURED EVIDENCE block (ranked, [n]-cited, ≤ 1,200 tokens)
                │
                ▼
      existing RAG: nomic-embed → Qdrant → bge reranker → literature chunks
                │
                ▼
      Llama-3.1-8B + RAFT adapter  ──►  HYPOTHESIS / MECHANISM / EVIDENCE / GAPS / CONFIDENCE
```

The graph lives in one file, `data/kg.db` (DuckDB or SQLite). It is rebuilt by a `run.bat kg` step and is read-only at query time, so it never conflicts with the single-process Qdrant lock.

### Tables

| table | key columns |
|---|---|
| `disease` | efo_id, name, synonyms, mesh_ids |
| `target` | ensembl_id, uniprot_id, symbol, name, function_text (UniProt), tissue |
| `disease_target` | efo_id, ensembl_id, overall_score, genetic, literature, animal, known_drug, rna_expression |
| `compound` | chembl_id, pref_name, smiles, max_phase, molecule_type, first_approval, black_box |
| `compound_target` | chembl_id, ensembl_id, mechanism (from `drug_mechanism`), action_type, best_pchembl, n_assays |
| `compound_indication` | chembl_id, efo_id, max_phase_for_ind, source |
| `trial` | nct_id, chembl_id (resolved by name/synonym), condition, phase, status, start, n, primary_outcome, has_results |
| `label_section` | chembl_id, section, text (from existing FDA pull) |

## 4. The query, concretely

For *"Which compounds have evidence for improving outcomes in decompensated NASH cirrhosis?"*:

1. Resolve to EFO ids for NASH, cirrhosis, hepatic decompensation, plus the user's standing topics (HE, HRS).
2. Pull top 25 targets per disease by OpenTargets score; keep the datatype breakdown so the answer can say "genetic + animal, no clinical" versus "known-drug".
3. Join `compound_target` for pChEMBL ≥ 6 (≤ 1 µM) or a curated mechanism entry; collapse to one row per compound with its best target, potency, phase, and whether it already has an indication in the liver-disease branch of EFO.
4. Split into three buckets that the model is told to keep separate:
   * **Approved / late-phase for this indication** (e.g., resmetirom, obeticholic acid, rifaximin, terlipressin, albumin) — cite trial ids and label sections.
   * **Approved elsewhere, target hit here, no liver trial** — the repurposing candidates. This bucket is the one nothing else in the pipeline can produce.
   * **Preclinical only** — potent tool compounds, no phase.
5. Render as `[n] (opentargets|chembl|uniprot|clinicaltrials) …` lines, same tag style as literature chunks, so `references()` and the unsupported-number check work unchanged.

Expected shape of the block for the liver question: ~10 targets (FXR/NR1H4, THRB, PPARA/D/G, FGF21/KLB, CCR2/CCR5, ASK1/MAP3K5, ACC, SCD1, TLR4, LOXL2, GLP1R), 20–40 compounds, 10–30 trials. Retrieval of literature chunks then runs on the original question **plus** the top compound names, which materially improves recall of the trial abstracts.

## 5. What the LLM is and is not asked to do

* Model reads: structured block + literature chunks. Model writes: synthesis, mechanism narrative, gaps, confidence.
* Model never supplies a number, phase, target or compound that is absent from the evidence block — the existing `unsupported_claims()` check flags any that slip through, and the block gives it something to cite for every figure.
* A second RAFT batch (`make_raft.py --gen kimi --graph`) generates mechanism-style questions from graph paths ("Which targets link X to Y and what compounds hit them?") so the adapter learns to reason over structured evidence, not only abstracts. ~1,000 samples is enough; it is cheap with thinking off.

## 6. Build steps (`run.bat kg`)

1. Download ChEMBL SQLite release to `data/chembl/` (one-time, ~4.5 GB compressed, ~25 GB unpacked; keep only the 7 tables we read, then drop the rest to ~2 GB).
2. OpenTargets: for each disease in `queries.json → diseases`, pull `associatedTargets` (top 100, all datatypes) and `knownDrugs`; for each target, `associatedDiseases` (for the reverse view).
3. UniProt: batch REST for every target's function/tissue text (~200 targets → 2 requests).
4. Build `kg.db`; also emit one text record per compound and per target into Qdrant (`source="kg"`) so semantic search finds them.
5. `rag_query.py --graph` (default on once built): prepend the structured block; `--graph-only` for the table without an LLM answer; `--bucket repurpose` to list only the untried-in-indication candidates.
6. `run.bat kg-refresh`: re-pull OpenTargets/UniProt monthly; ChEMBL quarterly on release.

Runtime: download-bound (ChEMBL) plus ~10 minutes of SQL. CPU/disk only — can run while both GPUs are busy.

## 7. Phasing

| phase | scope | outcome |
|---|---|---|
| A (first) | OpenTargets + ChEMBL + UniProt graph, `--graph` evidence block, liver diseases only | the liver-failure question gets a target/compound table with trial ids and a repurposing bucket |
| B | trials ↔ compounds resolved by name/synonym; openFDA label join; `--bucket` filters | answer distinguishes approved / trialed / untried |
| C | graph-derived RAFT batch, retrain adapter | model reasons over mechanism paths rather than pattern-matching abstracts |
| D (optional) | DrugBank if a license is bought; MIMIC-IV real-world outcomes as a separate local-only module | interactions/PK narrative; observational effect sizes |

## 8. When a real chemistry model *would* make sense

Only if the goal shifts to designing or scoring *new* molecules: property/ADMET prediction, target prediction from SMILES, generative design. That is a ChemBERTa/MolT5-class encoder or a GNN trained on ChEMBL, evaluated on held-out assays — a separate project with its own eval set, and it still feeds candidates into the graph above rather than replacing it. Nothing in the current question ("which existing compounds have evidence") needs it.

## 9. Open decisions

* Disease scope for phase A: liver branch only (NASH/MASH, cirrhosis, HE, HRS, ACLF, DILI) or the full `queries.json` topic list including post-cystoprostatectomy autonomic dysfunction.
* pChEMBL cutoff (6 is standard; 7 is stricter and shrinks the repurposing bucket).
* DuckDB vs SQLite (DuckDB is faster for the joins; SQLite avoids one more dependency). Default: DuckDB.
* Whether `--graph` should be on by default for every query or only when the disease resolver is confident.
