"""Generate the full speech with the fine-tuned model, best-of-N per segment.

For every transcript segment:
  * reference prompt = one of his OTHER segments (never the target itself), so
    the voice comes from the model + prompt, not from copying the target audio;
  * target duration = original segment duration, so timing follows the original;
  * N takes with different seeds, each scored by
      - pronunciation: CER of a Hassaniya Whisper transcription vs. the text,
      - voice: cosine similarity of WavLM speaker embeddings vs. his real clips;
  * the best take is placed at the segment's original start time.
No original audio is copied into the output.

Usage: python scripts/synth.py --ckpt ckpts/stage2/merged.pt --out out/run1 --takes 6
"""
import argparse
import csv
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from vocos import Vocos

import f5common as fc

SR, HOP = 24000, 256
REF_POOL = ["seg_013", "seg_003", "seg_002", "seg_015", "seg_005"]  # longer, clear clips


def levenshtein(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[len(b)]


def cer_norm(t):
    t = fc.norm_text(t)
    for a, b in {"أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه", "ى": "ي", "ق": "گ"}.items():
        t = t.replace(a, b)
    return "".join(c for c in t if c.isalpha())


def cer(hyp, ref):
    h, r = cer_norm(hyp), cer_norm(ref)
    return levenshtein(h, r) / max(1, len(r))


class Scorer:
    def __init__(self, voice_clips):
        from transformers import (AutoFeatureExtractor, WavLMForXVector,
                                  WhisperForConditionalGeneration, WhisperProcessor)
        self.asr_p = WhisperProcessor.from_pretrained("models/whisper-medium-hassaniya")
        self.asr = WhisperForConditionalGeneration.from_pretrained(
            "models/whisper-medium-hassaniya", torch_dtype=torch.float16).cuda().eval()
        self.sv_fe = AutoFeatureExtractor.from_pretrained("models/wavlm-sv")
        self.sv = WavLMForXVector.from_pretrained("models/wavlm-sv").cuda().eval()
        embs = [self.embed(librosa.load(p, sr=16000)[0]) for p in voice_clips]
        self.voice = torch.nn.functional.normalize(torch.stack(embs).mean(0), dim=-1)

    @torch.no_grad()
    def embed(self, wav16):
        x = self.sv_fe(wav16, sampling_rate=16000, return_tensors="pt").to("cuda")
        return torch.nn.functional.normalize(self.sv(**x).embeddings[0], dim=-1)

    @torch.no_grad()
    def transcribe(self, wav16):
        f = self.asr_p(wav16, sampling_rate=16000, return_tensors="pt").input_features.cuda().half()
        ids = self.asr.generate(f, max_new_tokens=200, num_beams=4, language="ar", task="transcribe")
        return self.asr_p.batch_decode(ids, skip_special_tokens=True)[0].strip()

    def score(self, wav24, text):
        w16 = librosa.resample(wav24, orig_sr=SR, target_sr=16000)
        hyp = self.transcribe(w16)
        sim = float(self.embed(w16) @ self.voice)
        c = cer(hyp, text)
        return {"cer": c, "sim": sim, "hyp": hyp, "score": sim - 1.5 * c}


def load_wav(p):
    y, sr = sf.read(p, dtype="float32")
    assert sr == SR
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--takes", type=int, default=6)
    ap.add_argument("--nfe", type=int, default=32)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--speed", type=float, default=1.0, help=">1 = shorter than original timing")
    ap.add_argument("--only", default=None, help="comma-separated segment ids (for testing)")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "takes").mkdir(parents=True, exist_ok=True)

    segs = list(csv.DictReader(open("data/transcript.tsv", encoding="utf-8"), delimiter="\t"))
    by_id = {s["id"]: s for s in segs}
    if args.only:
        segs = [s for s in segs if s["id"] in args.only.split(",")]

    model = fc.load_finetuned(args.ckpt, dtype=torch.float32)
    vocos = Vocos.from_hparams("models/vocos/config.yaml")
    vocos.load_state_dict(torch.load("models/vocos/pytorch_model.bin", map_location="cpu"))
    vocos = vocos.cuda().eval()

    # 1) generate all takes
    takes = {}
    for s in segs:
        sid, text = s["id"], s["text"]
        tgt_frames = int((float(s["end"]) - float(s["start"])) * SR / HOP / args.speed)
        refs = [r for r in REF_POOL if r != sid]
        takes[sid] = []
        for k in range(args.takes):
            rid = refs[k % len(refs)]
            ref = load_wav(f"data/segments/{rid}.wav")
            rms = np.sqrt((ref ** 2).mean())
            ref = ref * (0.1 / rms) if rms < 0.1 else ref
            with torch.no_grad():
                cond = model.mel_spec(torch.from_numpy(ref)[None].cuda()).permute(0, 2, 1)
                ref_len = cond.shape[1]
                gen, _ = model.sample(
                    cond=cond, text=[fc.tokenize(by_id[rid]["text"] + " " + text)],
                    duration=ref_len + tgt_frames, steps=args.nfe, cfg_strength=args.cfg,
                    sway_sampling_coef=-1.0, seed=1000 + k)
                mel = gen[:, ref_len:, :].permute(0, 2, 1).float()
                wav = vocos.decode(mel)[0].cpu().numpy()
            p = out / "takes" / f"{sid}_t{k}.wav"
            sf.write(p, wav, SR)
            takes[sid].append({"path": str(p), "ref": rid, "seed": 1000 + k})
        print("generated", sid, flush=True)
    del model, vocos
    torch.cuda.empty_cache()

    # 2) score and pick best take per segment
    scorer = Scorer([f"data/segments/{r}.wav" for r in REF_POOL])
    report = []
    for s in segs:
        sid = s["id"]
        for t in takes[sid]:
            t.update(scorer.score(load_wav(t["path"]), s["text"]))
        best = max(takes[sid], key=lambda t: t["score"])
        report.append({"id": sid, "text": s["text"], "best": best, "all": takes[sid]})
        print(f"{sid} cer {best['cer']:.2f} sim {best['sim']:.3f} | {best['hyp']}", flush=True)

    # 3) assemble on the original timeline
    total = float(segs[-1]["end"]) + 0.5
    track = np.zeros(int(total * SR), dtype=np.float32)
    for r, s in zip(report, segs):
        w = load_wav(r["best"]["path"])
        w, _ = librosa.effects.trim(w, top_db=40)
        fade = int(0.02 * SR)
        w[:fade] *= np.linspace(0, 1, fade)
        w[-fade:] *= np.linspace(1, 0, fade)
        a = int(float(s["start"]) * SR)
        b = min(len(track), a + len(w))
        track[a:b] += w[: b - a]
    track = track / (np.abs(track).max() + 1e-9) * 0.89
    sf.write(out / "full.wav", track, SR)
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    m = np.mean([r["best"]["cer"] for r in report]), np.mean([r["best"]["sim"] for r in report])
    print(f"mean CER {m[0]:.3f}  mean voice similarity {m[1]:.3f}  -> {out/'full.wav'} ({total:.1f}s)")


if __name__ == "__main__":
    main()
