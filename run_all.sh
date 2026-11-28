#!/usr/bin/env bash
# Full pipeline on a Colab/Kaggle T4 (16 GB). ~30-40 min end to end.
set -euo pipefail
export PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
STAGE1_STEPS=${STAGE1_STEPS:-500}
STAGE2_STEPS=${STAGE2_STEPS:-100}
TAKES=${TAKES:-5}

echo "== [1/6] install"
pip install -q "f5-tts==1.2.0" "transformers==4.46.3" "datasets==3.1.0" "huggingface_hub<1.0" librosa soundfile omegaconf 2>&1 | tail -2

echo "== [2/6] check voice clips"
ls data/segments/seg_000.wav >/dev/null 2>&1 || { echo "Run first: python scripts/prepare_voice.py speech.mp4"; exit 1; }

echo "== [3/6] download data + models (retries; log in with an HF token to avoid 429 rate limits)"
HF_HUB_DISABLE_XET=1 python - <<'PY'
import time
from huggingface_hub import snapshot_download
JOBS = [
    dict(repo_id="MauriAI-lab/hassaniya-read-speech-v1", repo_type="dataset", local_dir="data/hsread_repo"),
    dict(repo_id="IbrahimSalah/Arabic-F5-TTS-v2", local_dir="models/arabic-f5-v2",
         allow_patterns=["*.yaml", "vocab.txt", "model_547500_8_18.pt"]),
    dict(repo_id="DesertMindAI/ASR-hassaniya-whisper-medium-v1", local_dir="models/whisper-medium-hassaniya",
         allow_patterns=["*.json", "*.txt", "*.safetensors"]),
    dict(repo_id="microsoft/wavlm-base-plus-sv", local_dir="models/wavlm-sv", allow_patterns=["*.json", "*.bin"]),
    dict(repo_id="charactr/vocos-mel-24khz", local_dir="models/vocos", allow_patterns=["*.yaml", "*.bin"]),
]
for job in JOBS:
    for i in range(12):
        try:
            snapshot_download(**job, max_workers=2)
            print("ok", job["repo_id"], flush=True)
            break
        except Exception as e:
            print(f"retry {i+1}/12 {job['repo_id']}: {str(e)[:100]}", flush=True)
            time.sleep(30)
    else:
        raise SystemExit("download failed: " + job["repo_id"])
PY

echo "== [4/6] prepare Hassaniya training data"
python scripts/prep_hsread.py data/hsread_repo/audio data/train_hsread

echo "== [5/6] stage 1: Hassaniya pronunciation (LoRA)"
python -u scripts/train_lora.py --data data/train_hsread/metadata.tsv --out ckpts/stage1 \
  --steps $STAGE1_STEPS --frames 8000 --max-samples 24 --accum 1 --save-every 100000
echo "== stage 2: speaker adaptation"
python -u scripts/train_lora.py --init ckpts/stage1/merged.pt \
  --data data/train_speaker/metadata.tsv:1.0 --data data/train_hsread/metadata.tsv:0.5 \
  --out ckpts/stage2 --steps $STAGE2_STEPS --lr 5e-5 --rank 16 --frames 8000 --max-samples 24 --accum 1 --save-every 100000

echo "== [6/6] synthesis, best of $TAKES takes per sentence"
python -u scripts/synth.py --ckpt ckpts/stage2/merged.pt --out out/final --takes $TAKES

echo "== auto-fix: regenerate weak sentences (CER > 0.25) with natural duration"
WEAK=$(python -c "import json;print(','.join(r['id'] for r in json.load(open('out/final/report.json')) if r['best']['cer']>0.25))")
if [ -n "$WEAK" ]; then
  echo "weak: $WEAK"
  python -u scripts/fix_segments.py --ckpt ckpts/stage2/merged.pt --run out/final --ids "$WEAK" --takes 8 || echo "auto-fix failed, keeping first version"
fi
ffmpeg -hide_banner -loglevel error -y -i out/final/full.wav -c:a libmp3lame -b:a 192k out/final/mokhtar_ould_daddah_hassaniya_tts.mp3

# Uploading is off by default: PUBLISH=1 HF_REPO=user/name bash run_all.sh
if [ "${PUBLISH:-0}" = 1 ]; then
  : "${HF_REPO:?set HF_REPO=user/name}"
  python scripts/publish.py model
  python scripts/publish.py final
fi
echo "DONE -> out/final/mokhtar_ould_daddah_hassaniya_tts.mp3"
