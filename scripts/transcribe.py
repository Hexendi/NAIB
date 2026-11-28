"""Draft a transcript of each segment with two Hassaniya Whisper fine-tunes.

Usage: python scripts/transcribe.py data/segments
Writes data/segments/asr_draft.tsv (id, start, end, model_a, model_b).
The draft MUST be corrected by a Hassaniya speaker before it is used.
"""
import csv
import sys
from pathlib import Path

import librosa
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

MODELS = {"small": "models/whisper-hassaniya", "medium": "models/whisper-medium-hassaniya"}


def run(model_dir, wavs):
    proc = WhisperProcessor.from_pretrained(model_dir)
    model = WhisperForConditionalGeneration.from_pretrained(model_dir, torch_dtype=torch.float16).cuda().eval()
    out = []
    for w in wavs:
        audio, _ = librosa.load(w, sr=16000)
        feats = proc(audio, sampling_rate=16000, return_tensors="pt").input_features.cuda().half()
        with torch.no_grad():
            ids = model.generate(feats, max_new_tokens=200, num_beams=5, language="ar", task="transcribe")
        out.append(proc.batch_decode(ids, skip_special_tokens=True)[0].strip())
    del model
    torch.cuda.empty_cache()
    return out


def main(seg_dir):
    seg_dir = Path(seg_dir)
    rows = list(csv.DictReader(open(seg_dir / "segments.tsv", encoding="utf-8"), delimiter="\t"))
    wavs = [seg_dir / f"{r['id']}.wav" for r in rows]
    res = {name: run(path, wavs) for name, path in MODELS.items()}
    with open(seg_dir / "asr_draft.tsv", "w", encoding="utf-8") as f:
        f.write("id\tstart\tend\t" + "\t".join(MODELS) + "\n")
        for i, r in enumerate(rows):
            f.write(f"{r['id']}\t{r['start']}\t{r['end']}\t" + "\t".join(res[m][i] for m in MODELS) + "\n")
            print(f"{r['id']} [{r['start']}-{r['end']}]")
            for m in MODELS:
                print(f"  {m:6s}: {res[m][i]}")


if __name__ == "__main__":
    main(sys.argv[1])
