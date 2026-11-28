"""Prepare MauriAI Hassaniya read-speech for F5-TTS fine-tuning.

Usage: python scripts/prep_hsread.py data/hsread_repo/audio data/train_hsread
Resamples to 24 kHz mono, normalises text, writes metadata.tsv (path, text, duration, speaker).
"""
import json
import re
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

CHAR_MAP = {"ی": "ي", "ک": "ك", "ڭ": "گ", "ـ": ""}  # unify Persian/Maghrebi forms, drop tatweel


def norm_text(t: str) -> str:
    t = "".join(CHAR_MAP.get(c, c) for c in t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def main(src, dst):
    src, dst = Path(src), Path(dst)
    (dst / "wavs").mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(src / "metadata.jsonl", encoding="utf-8")]
    out, total = [], 0.0
    for r in rows:
        y, _ = librosa.load(src / r["file_name"], sr=24000, mono=True)
        y, _ = librosa.effects.trim(y, top_db=40)
        dur = len(y) / 24000
        if not 1.0 <= dur <= 28.0:  # F5 batches by frames; skip very long clips to fit 4 GB
            continue
        y = y / (np.abs(y).max() + 1e-9) * 0.9
        p = dst / "wavs" / f"{r['id']}.wav"
        sf.write(p, y, 24000)
        out.append(f"{p}\t{norm_text(r['text'])}\t{dur:.2f}\t{r['speaker_id']}")
        total += dur
    (dst / "metadata.tsv").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"{len(out)}/{len(rows)} clips kept, {total/3600:.2f} h")


if __name__ == "__main__":
    main(*sys.argv[1:3])
