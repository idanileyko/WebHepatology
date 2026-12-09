param([string]$Step = "setup", [string]$Arg = "")
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force -Path logs | Out-Null
$log = "logs\$Step.log"
$done = "logs\$Step.done"
Remove-Item -Force $done -ErrorAction SilentlyContinue
"=== $Step start $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') arg='$Arg' ===" | Tee-Object -FilePath $log

function Run($cmd) {
    ">> $cmd" | Tee-Object -FilePath $log -Append
    # Merge stderr into stdout, stream to console and log
    cmd /c "$cmd 2>&1" | Tee-Object -FilePath $log -Append
    return $LASTEXITCODE
}

$venvPy = ".venv\Scripts\python.exe"
# secrets.env (optional, git-ignored): one KEY=VALUE per line, e.g. CORE_API_KEY=..., S2_API_KEY=..., ANTHROPIC_API_KEY=..., OPENALEX_MAILTO=...
if (Test-Path "secrets.env") {
    Get-Content "secrets.env" | ForEach-Object {
        if ($_ -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2].Trim('"'), "Process") }
    }
}
$env:PYTHONUNBUFFERED = "1"     # live progress in logs
$env:PYTHONIOENCODING = "utf-8"

if ($Step -eq "setup") {
    Run "python --version"
    Run "nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv"
    # Unsloth/bitsandbytes need Python 3.11/3.12 - uv fetches 3.12 itself, whatever the system python is
    Run "python -m pip install --user --upgrade uv"
    if (-not (Test-Path $venvPy)) { Run "python -m uv venv --python 3.12 .venv" }
    $uv = "python -m uv pip install --python $venvPy"
    Run "$uv torch --index-url https://download.pytorch.org/whl/cu128"
    Run "$uv triton-windows"
    Run "$uv -r requirements.txt"
    Run "$venvPy check_env.py"
}
elseif ($Step -eq "ingest") {
    if (-not $Arg) { $Arg = "glioblastoma" }
    Run "$venvPy ingest.py --topic `"$Arg`" --pubmed 3000 --trials 800 --opentargets --since 2015"
    Run "$venvPy ingest.py --stats"
}
elseif ($Step -eq "deps") {
    Run "python -m uv pip install --python $venvPy -r requirements.txt"
}
elseif ($Step -eq "corpus") {
    if (-not $Arg) { $Arg = "queries.json" }
    Run "python -m uv pip install --python $venvPy -q -r requirements.txt"
    Run "$venvPy ingest.py --queries `"$Arg`""
    Run "$venvPy ingest.py --stats"
}
elseif ($Step -eq "smoke") {
    Run "$venvPy train_medical_model.py --max_samples 300 --artificial 300 --epochs 1 --eval_n 20"
}
elseif ($Step -eq "train") {
    Run "$venvPy train_medical_model.py"
}
elseif ($Step -eq "raft") {
    if (-not $Arg) { $Arg = "3000" }
    Run "$venvPy make_raft.py --n $Arg --gen local --resume"
}
elseif ($Step -eq "raft-kimi") {
    if (-not $Arg) { $Arg = "3000" }
    Run "$venvPy make_raft.py --n $Arg --gen kimi --resume"
}
elseif ($Step -eq "raft-synth") {
    if (-not $Arg) { $Arg = "1500" }
    Run "$venvPy make_raft.py --mode synth --n $Arg --gen kimi --resume"
}
elseif ($Step -eq "raft-lmstudio") {
    if (-not $Arg) { $Arg = "3000" }
    Run "$venvPy make_raft.py --n $Arg --gen lmstudio --resume"
}
elseif ($Step -eq "train-raft") {
    # batch 1 x accum 16 = same effective batch as 2x8 but ~2 GB less VRAM: RAFT samples are ~2K tokens and
    # 2x8 spills into Windows shared GPU memory on a 12 GB card (25x slowdown)
    Run "$venvPy train_medical_model.py --dataset pubmedqa,data/raft.jsonl,data/raft_synth.jsonl --batch_size 1 --grad_accum 16"
}
elseif ($Step -eq "train-v4") {
    # synthesis-heavy mix: raft_synth x2 + 1200 clean single-source RAFT + PubMedQA (1k labeled + 3k artificial)
    Run "$venvPy train_medical_model.py --dataset pubmedqa,data/sft_v4.jsonl --artificial 3000 --batch_size 1 --grad_accum 16"
}
elseif ($Step -eq "consult-gen") {
    # consult dialogues (probe -> answers -> ASSESSMENT/PLAN) from the corpus via Kimi; ~$5 per 1500
    if (-not $Arg) { $Arg = "1500" }
    Run "$venvPy make_consult.py --n $Arg --gen kimi --resume"
}
elseif ($Step -eq "consult-eval-gen") {
    # held-out set with a different seed (never trained on)
    if (-not $Arg) { $Arg = "100" }
    Run "$venvPy make_consult.py --n $Arg --gen kimi --seed 7 --out data/consult_eval.jsonl"
}
elseif ($Step -eq "train-v5") {
    # v5 = v4 mix + consult dialogues x2 (~30% of samples), loss on assistant turns only, longer context for 4-turn rows
    Run "$venvPy train_medical_model.py --dataset pubmedqa,data/sft_v4.jsonl,data/consult.jsonl*2 --artificial 1500 --responses_only --max_seq_length 3072 --batch_size 1 --grad_accum 16"
}
elseif ($Step -eq "train-v5-resume") {
    Run "$venvPy train_medical_model.py --dataset pubmedqa,data/sft_v4.jsonl,data/consult.jsonl*2 --artificial 1500 --responses_only --max_seq_length 3072 --batch_size 1 --grad_accum 16 --resume"
}
elseif ($Step -eq "train-v6") {
    # v6 = v4 mix + all consult dialogues x2, loss on assistant turns, 6144-token window -> needs the 16 GB card (5060 Ti)
    $env:CUDA_VISIBLE_DEVICES = "1"
    Run "$venvPy train_medical_model.py --dataset pubmedqa,data/sft_v4.jsonl,data/consult.jsonl*2 --artificial 1500 --responses_only --max_seq_length 6144 --batch_size 1 --grad_accum 16 --output_dir medical-model-output-v6"
}
elseif ($Step -eq "train-v6-resume") {
    $env:CUDA_VISIBLE_DEVICES = "1"
    Run "$venvPy train_medical_model.py --dataset pubmedqa,data/sft_v4.jsonl,data/consult.jsonl*2 --artificial 1500 --responses_only --max_seq_length 6144 --batch_size 1 --grad_accum 16 --output_dir medical-model-output-v6 --resume"
}
elseif ($Step -eq "smoke-v6") {
    # 40 samples, 1 epoch: measures step time + VRAM on the 5060 Ti before committing to the overnight run
    $env:CUDA_VISIBLE_DEVICES = "1"
    Run "$venvPy train_medical_model.py --dataset data/consult.jsonl --max_samples 40 --epochs 1 --eval_n 5 --responses_only --max_seq_length 6144 --batch_size 1 --grad_accum 4 --output_dir medical-model-output-smoke"
}
elseif ($Step -eq "eval-medqa") {
    # USMLE-style knowledge eval, closed-book, base vs current adapter; liver slice also with RAG. ~40 min on the 4070 Ti.
    $env:CUDA_VISIBLE_DEVICES = "0"
    Run "$venvPy eval_medqa.py --rag"
    Run "$venvPy eval_medqa.py --rag --no-lora"
}
elseif ($Step -eq "eval-medqa-core") {
    # closed-book only (no --rag): medqa/mmlu_med/medmcqa/liver, base vs current adapter. ~6 min total - reliable,
    # use this if the --rag liver pass hangs/stalls (retrieval+rerank pass is the flaky part, not the core benchmarks).
    $env:CUDA_VISIBLE_DEVICES = "0"
    Run "$venvPy eval_medqa.py"
    Run "$venvPy eval_medqa.py --no-lora"
}
elseif ($Step -eq "query-consult") {
    if ($Arg) { Run "$venvPy rag_query.py --consult --save -q `"$Arg`"" } else { Run "$venvPy rag_query.py --consult --save" }
}
elseif ($Step -eq "consult-eval") {
    # v5 (lora-adapter), v4 (lora-adapter-v4-acc71) and the base model on the held-out consults, Kimi as judge
    if (-not $Arg) { $Arg = "100" }
    $env:CUDA_VISIBLE_DEVICES = "0"     # 4070 Ti: ~10x faster than the 5060 Ti for 4-bit generation
    Run "$venvPy eval_consult.py --n $Arg"
    Run "$venvPy eval_consult.py --n $Arg --no-lora"
}
elseif ($Step -eq "consult-eval-v4") {
    # v4 on the OTHER gpu (4070 Ti) so it can run at the same time as consult-eval
    if (-not $Arg) { $Arg = "100" }
    $env:LORA_DIR = "$PSScriptRoot\medical-model-output\lora-adapter-v4-acc71"
    $env:CUDA_VISIBLE_DEVICES = "0"
    Run "$venvPy eval_consult.py --n $Arg"
}
elseif ($Step -eq "train-raft-resume") {
    Run "$venvPy train_medical_model.py --dataset pubmedqa,data/raft.jsonl,data/raft_synth.jsonl --batch_size 1 --grad_accum 16 --resume"
}
elseif ($Step -eq "query") {
    if (-not $Arg) { $Arg = "Which compounds or molecules have evidence for improving outcomes in decompensated NASH cirrhosis and liver failure?" }
    Run "$venvPy rag_query.py --save -q `"$Arg`""
}
elseif ($Step -eq "retrieve") {
    if (-not $Arg) { $Arg = "What is the evidence for midodrine in cirrhosis?" }
    Run "$venvPy rag_query.py --retrieve-only --top_k 12 -q `"$Arg`""
}
elseif ($Step -eq "oai-check") {
    if (-not $Arg) { $Arg = "queries.json" }
    Run "$venvPy ingest.py --oai_check --queries `"$Arg`""
}
elseif ($Step -eq "stats") {
    Run "$venvPy ingest.py --stats"
}
elseif ($Step -eq "env") {
    Run "$venvPy check_env.py"
}
else {
    "unknown step '$Step' (setup|deps|ingest|corpus|smoke|train|raft|raft-kimi|raft-synth|raft-lmstudio|train-raft|train-v4|train-raft-resume|consult-gen|consult-eval-gen|train-v5|train-v5-resume|train-v6|train-v6-resume|smoke-v6|eval-medqa|eval-medqa-core|query-consult|consult-eval|consult-eval-v4|retrieve|query|stats|oai-check|env)" | Tee-Object -FilePath $log -Append
}

"=== $Step end $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') exit=$LASTEXITCODE ===" | Tee-Object -FilePath $log -Append
"$LASTEXITCODE" | Out-File $done
