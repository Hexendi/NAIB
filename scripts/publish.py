"""Publish to the Hugging Face Hub (uses the token from `huggingface_hub.login`).

  python scripts/publish.py model  # fp16 safetensors + vocab + config, right after training
  python scripts/publish.py final  # recording, report, code, model card
Set HF_REPO (default hexnd/hassaniya-f5-tts-naib). DRY_RUN=1 builds files without uploading.
"""
import os
import shutil
import sys
import time
from pathlib import Path

REPO = os.environ.get("HF_REPO", "hexnd/hassaniya-f5-tts-naib")
DRY = os.environ.get("DRY_RUN") == "1"
STAGE = Path("publish")


def retry(fn, *a, **kw):
    for i in range(6):
        try:
            return fn(*a, **kw)
        except Exception as e:  # network hiccups / rate limits
            print(f"upload retry {i+1}: {str(e)[:120]}", flush=True)
            time.sleep(20)
    raise SystemExit("upload failed")


def main(what):
    STAGE.mkdir(exist_ok=True)
    if what == "model":
        import torch
        from safetensors.torch import save_file
        sd = torch.load("ckpts/stage2/merged.pt", map_location="cpu", weights_only=True)
        save_file({k: v.half().contiguous() for k, v in sd.items()}, STAGE / "model.safetensors")
        shutil.copy("models/vocab_hassaniya.txt", STAGE / "vocab.txt")
        shutil.copy("models/arabic-f5-v2/F5TTS_Base_8_18.yaml", STAGE / "F5TTS_Base_8_18.yaml")
        files = ["model.safetensors", "vocab.txt", "F5TTS_Base_8_18.yaml"]
    else:
        shutil.copy("out/final/mokhtar_ould_daddah_hassaniya_tts.mp3", STAGE)
        shutil.copy("out/final/report.json", STAGE)
        shutil.copy("data/transcript.tsv", STAGE)
        shutil.copy("run_all.sh", STAGE)
        shutil.copy("README.md", STAGE)
        files = ["mokhtar_ould_daddah_hassaniya_tts.mp3", "report.json", "transcript.tsv", "run_all.sh", "README.md"]
    if DRY:
        print("dry run, built:", [str(STAGE / f) for f in files])
        return
    from huggingface_hub import HfApi
    api = HfApi()
    retry(api.create_repo, REPO, exist_ok=True)
    for f in files:
        retry(api.upload_file, path_or_fileobj=str(STAGE / f), path_in_repo=f, repo_id=REPO)
        print("uploaded", f, flush=True)
    if what == "final":
        retry(api.upload_folder, folder_path="scripts", path_in_repo="scripts", repo_id=REPO,
              ignore_patterns=["__pycache__/*"])
    print(f"PUBLISHED {what}: https://huggingface.co/{REPO}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
