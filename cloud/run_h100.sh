#!/usr/bin/env bash
# MedModel - one-shot training on a rented GPU (RunPod / Lambda / Vast, any CUDA 12.x PyTorch image).
#   bash cloud/run_h100.sh                # default: the v4 synthesis-heavy mix, 2 epochs
#   bash cloud/run_h100.sh --epochs 3     # any extra args go straight to train_medical_model.py
# Output: lora-adapter-cloud.zip next to this folder -> unzip into MedModel\medical-model-output\ on the MSI.
set -euo pipefail
cd "$(dirname "$0")/.."
echo "== GPU"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "== deps"
pip install -q --upgrade pip
pip install -q unsloth unsloth_zoo
pip install -q datasets trl peft bitsandbytes accelerate hf_transfer
export HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1
if [ -n "${HF_TOKEN:-}" ]; then huggingface-cli login --token "$HF_TOKEN" >/dev/null 2>&1 || true; fi
DATASET="${DATASET:-pubmedqa,data/sft_v4.jsonl}"
EXTRA="${EXTRA:-}"   # v5 on the H100: DATASET="pubmedqa,data/sft_v4.jsonl,data/consult.jsonl*2" ARTIFICIAL=1500 EXTRA="--responses_only" bash cloud/run_h100.sh
echo "== train  dataset=$DATASET"
python train_medical_model.py --dataset "$DATASET" --artificial "${ARTIFICIAL:-3000}" \
  --batch_size "${BATCH:-8}" --grad_accum "${ACCUM:-2}" --max_seq_length "${SEQ:-4096}" \
  --output_dir medical-model-output $EXTRA "$@" 2>&1 | tee train_cloud.log
echo "== pack"
rm -f lora-adapter-cloud.zip
( cd medical-model-output && zip -qr ../lora-adapter-cloud.zip lora-adapter training_config.json )
ls -la lora-adapter-cloud.zip
echo "DONE - download lora-adapter-cloud.zip (Jupyter: right-click -> Download), unzip into MedModel\\medical-model-output\\ (replace lora-adapter), run QUERY.bat. Then STOP the pod."
