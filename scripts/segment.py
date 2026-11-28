"""Split the separated vocal track into utterance-sized segments at pauses.

Usage: python scripts/segment.py data/raw/vocals_24k.wav data/segments
Writes seg_XXX.wav (24 kHz mono) plus segments.tsv (id, start, end).
"""
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

MIN_LEN, MAX_LEN, PAD = 2.0, 12.0, 0.15


def main(src: str, out_dir: str, top_db: float = 32.0) -> None:
    y, sr = librosa.load(src, sr=24000, mono=True)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Voiced intervals, then greedily merge neighbours into MIN_LEN..MAX_LEN chunks.
    iv = librosa.effects.split(y, top_db=top_db, frame_length=1024, hop_length=256)
    iv = [(s / sr, e / sr) for s, e in iv if (e - s) / sr > 0.12]
    chunks, cur = [], None
    for s, e in iv:
        if cur is None:
            cur = [s, e]
        elif e - cur[0] <= MAX_LEN and (cur[1] - cur[0] < MIN_LEN or s - cur[1] < 0.25):
            cur[1] = e
        else:
            chunks.append(cur)
            cur = [s, e]
    if cur:
        chunks.append(cur)

    rows = []
    for i, (s, e) in enumerate(chunks):
        s, e = max(0.0, s - PAD), min(len(y) / sr, e + PAD)
        if e - s < 0.8:
            continue
        seg = y[int(s * sr): int(e * sr)]
        seg = seg / (np.abs(seg).max() + 1e-9) * 0.9
        sid = f"seg_{len(rows):03d}"
        sf.write(out / f"{sid}.wav", seg, sr)
        rows.append(f"{sid}\t{s:.2f}\t{e:.2f}")
    (out / "segments.tsv").write_text("id\tstart\tend\n" + "\n".join(rows) + "\n", encoding="utf-8")
    print(f"{len(rows)} segments, total {sum(float(r.split()[2]) - float(r.split()[1]) for r in rows):.1f}s")
    print("\n".join(rows))


if __name__ == "__main__":
    main(*sys.argv[1:3])
