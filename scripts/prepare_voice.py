"""Rebuild the voice clips from your own copy of the speech video (audio is not stored in this repo).
Usage: pip install demucs && python scripts/prepare_voice.py speech.mp4"""
import csv, subprocess, sys
from pathlib import Path
import librosa, numpy as np, soundfile as sf
raw, seg = Path("data/raw"), Path("data/segments")
raw.mkdir(parents=True, exist_ok=True); seg.mkdir(parents=True, exist_ok=True)
subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", sys.argv[1], "-vn", "-ac", "2", "-ar", "44100", str(raw / "speech.wav")], check=True)
subprocess.run([sys.executable, "-m", "demucs", "-n", "htdemucs_ft", "--two-stems=vocals", "-o", "data/demucs", str(raw / "speech.wav")], check=True)
y, sr = librosa.load("data/demucs/htdemucs_ft/speech/vocals.wav", sr=24000, mono=True)
rows = list(csv.DictReader(open("data/transcript.tsv", encoding="utf-8"), delimiter="\t"))
for r in rows:
    c = y[int(float(r["start"]) * sr): int(float(r["end"]) * sr)]
    sf.write(seg / f"{r['id']}.wav", c / (np.abs(c).max() + 1e-9) * 0.9, sr)
print(len(rows), "clips written to", seg)
