"""Regenerate weak segments with more takes and a natural duration, then re-assemble.

Short texts that sit in long original slots (pauses/applause) make the model invent
extra syllables. Here the target duration is estimated from his own speaking rate
(seconds per character on well-scored segments) and capped by the original slot.

Usage: python scripts/fix_segments.py --ckpt ckpts/stage2/merged.pt --run out/final \
           --ids seg_017,seg_006,seg_002 --takes 10
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from vocos import Vocos

import f5common as fc
from synth import HOP, REF_POOL, SR, Scorer, cer_norm, load_wav


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--run", default="out/final")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--takes", type=int, default=10)
    ap.add_argument("--nfe", type=int, default=32)
    ap.add_argument("--cfg", type=float, default=2.0)
    args = ap.parse_args()
    run = Path(args.run)
    ids = args.ids.split(",")
    segs = list(csv.DictReader(open("data/transcript.tsv", encoding="utf-8"), delimiter="\t"))
    by_id = {s["id"]: s for s in segs}
    report = {r["id"]: r for r in json.load(open(run / "report.json", encoding="utf-8"))}
    if not (run / "report_before_fix.json").exists():
        shutil.copy(run / "report.json", run / "report_before_fix.json")
        shutil.copy(run / "full.wav", run / "full_before_fix.wav")

    # his speaking rate (s/char) from segments that scored well
    rates = [(float(s["end"]) - float(s["start"])) / max(1, len(cer_norm(s["text"])))
             for s in segs if s["id"] in report and report[s["id"]]["best"]["cer"] <= 0.2]
    rate = float(np.median(rates)) if rates else 0.12

    model = fc.load_finetuned(args.ckpt, dtype=torch.float32)
    vocos = Vocos.from_hparams("models/vocos/config.yaml")
    vocos.load_state_dict(torch.load("models/vocos/pytorch_model.bin", map_location="cpu"))
    vocos = vocos.cuda().eval()
    (run / "takes_fix").mkdir(exist_ok=True)
    new = {}
    for sid in ids:
        s = by_id[sid]
        slot = float(s["end"]) - float(s["start"])
        est = max(0.9, len(cer_norm(s["text"])) * rate)
        durs = sorted({round(min(slot, est * f), 2) for f in (1.0, 1.2, 1.4)} | {round(slot, 2)})
        refs = [r for r in REF_POOL if r != sid]
        new[sid] = []
        for k in range(args.takes):
            rid, dur = refs[k % len(refs)], durs[k % len(durs)]
            ref = load_wav(f"data/segments/{rid}.wav")
            rms = np.sqrt((ref ** 2).mean())
            ref = ref * (0.1 / rms) if rms < 0.1 else ref
            with torch.no_grad():
                cond = model.mel_spec(torch.from_numpy(ref)[None].cuda()).permute(0, 2, 1)
                ref_len = cond.shape[1]
                gen, _ = model.sample(cond=cond, text=[fc.tokenize(by_id[rid]["text"] + " " + s["text"])],
                                      duration=ref_len + int(dur * SR / HOP), steps=args.nfe,
                                      cfg_strength=args.cfg, sway_sampling_coef=-1.0, seed=5000 + k)
                wav = vocos.decode(gen[:, ref_len:, :].permute(0, 2, 1).float())[0].cpu().numpy()
            p = run / "takes_fix" / f"{sid}_f{k}.wav"
            sf.write(p, wav, SR)
            new[sid].append({"path": str(p), "ref": rid, "seed": 5000 + k, "dur": dur})
        print("generated", sid, "durations", durs, flush=True)
    del model, vocos
    torch.cuda.empty_cache()

    scorer = Scorer([f"data/segments/{r}.wav" for r in REF_POOL])
    for sid in ids:
        for t in new[sid]:
            t.update(scorer.score(load_wav(t["path"]), by_id[sid]["text"]))
        old = report.get(sid, {}).get("best")
        best = max(new[sid] + ([old] if old else []), key=lambda t: t["score"])
        report[sid] = {"id": sid, "text": by_id[sid]["text"], "best": best,
                       "all": report.get(sid, {}).get("all", []) + new[sid]}
        tag = "improved" if best is not old else "kept old"
        print(f"{sid} {tag}: cer {best['cer']:.2f} sim {best['sim']:.3f} | {best['hyp']}", flush=True)

    total = float(segs[-1]["end"]) + 0.5
    track = np.zeros(int(total * SR), dtype=np.float32)
    for s in segs:
        if s["id"] not in report:
            continue
        w, _ = librosa.effects.trim(load_wav(report[s["id"]]["best"]["path"]), top_db=40)
        fade = int(0.02 * SR)
        w[:fade] *= np.linspace(0, 1, fade)
        w[-fade:] *= np.linspace(1, 0, fade)
        a = int(float(s["start"]) * SR)
        b = min(len(track), a + len(w))
        track[a:b] += w[: b - a]
    track = track / (np.abs(track).max() + 1e-9) * 0.89
    sf.write(run / "full.wav", track, SR)
    ordered = [report[s["id"]] for s in segs if s["id"] in report]
    (run / "report.json").write_text(json.dumps(ordered, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"mean CER {np.mean([r['best']['cer'] for r in ordered]):.3f}  "
          f"mean sim {np.mean([r['best']['sim'] for r in ordered]):.3f}  -> {run/'full.wav'}")


if __name__ == "__main__":
    main()
