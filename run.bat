@echo off
REM One-click runner. Double-click for setup, or from a terminal:
REM   run.bat setup                      install venv + torch cu128 + deps, check GPUs
REM   run.bat ingest "glioblastoma"      pull PubMed/CT.gov/OpenTargets -> Qdrant (simple topic)
REM   run.bat corpus [queries.json]      batch of named PubMed search strings (MeSH/Boolean) -> Qdrant
REM                                      (+ PMC full text, FDA labels, and any PDFs in data\pdfs\)
REM   run.bat deps                       (re)install python deps into .venv
REM   run.bat smoke                      10-min training smoke test
REM   run.bat train                      full QLoRA run (PubMedQA)
REM   run.bat raft [N]                   build N synthetic Q/A from YOUR corpus (5060 Ti, ~1.5 h for 3000)
REM   run.bat train-raft                 QLoRA on PubMedQA + data\raft.jsonl
REM   run.bat retrieve "your question"   show top-12 evidence hits only (no LLM, fast)
REM   run.bat query "your question"      RAG answer with citations (base model until a RAFT adapter exists; --lora to force)
REM   STOP_TRAIN.bat                     kill a running training job (and the window that could restart it)
REM   run.bat oai-check                  verify university OAI-PMH repositories in queries.json, list their thesis/medical sets
REM   run.bat stats                      what's in the vector DB
REM Everything is logged to logs\<step>.log
cd /d "%~dp0"
if "%~1"=="" (set STEP=setup) else (set STEP=%~1)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" -Step %STEP% -Arg "%~2"
if "%~1"=="" pause
