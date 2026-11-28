"""LoRA fine-tuning of Arabic F5-TTS for Hassaniya on a 4 GB GPU.

Frozen base weights + low-rank adapters on every attention/feed-forward linear
layer of the DiT, plus a fully trainable text embedding (so the model learns
undiacritised Hassaniya spelling and the new 'گ' character). fp16 autocast and
activation checkpointing keep peak memory under ~3.5 GB.

Stage 1 (Hassaniya pronunciation):
  python scripts/train_lora.py --data data/train_hsread/metadata.tsv \
      --out ckpts/stage1 --steps 3000
Stage 2 (speaker adaptation, mixed with some Hassaniya to avoid forgetting):
  python scripts/train_lora.py --init ckpts/stage1/merged.pt \
      --data data/train_speaker/metadata.tsv:1.0 --data data/train_hsread/metadata.tsv:0.25 \
      --out ckpts/stage2 --steps 600 --lr 5e-5
"""
import argparse
import math
import random
import re
import time
from pathlib import Path

import soundfile as sf
import torch
import torch.nn as nn

import f5common as fc


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        self.scale = alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.A.t().to(x.dtype) @ self.B.t().to(x.dtype)) * self.scale

    def merged(self) -> nn.Linear:
        with torch.no_grad():
            w = self.base.weight.float() + (self.B.float() @ self.A.float()) * self.scale
            self.base.weight.data = w.to(self.base.weight.dtype)
        return self.base


TARGET = re.compile(r"transformer\.transformer_blocks\.\d+\.(attn\.(to_q|to_k|to_v|to_out\.0)|ff\.ff\.(0\.0|2))$")


def inject_lora(model, r, alpha, dropout):
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and TARGET.match(n)]
    for n in names:
        parent, attr = model.get_submodule(n.rsplit(".", 1)[0]), n.rsplit(".", 1)[1]
        setattr(parent, attr, LoRALinear(getattr(parent, attr), r, alpha, dropout))
    return len(names)


def merge_lora(model):
    for n, m in list(model.named_modules()):
        if isinstance(m, LoRALinear):
            parent, attr = model.get_submodule(n.rsplit(".", 1)[0]), n.rsplit(".", 1)[1]
            setattr(parent, attr, m.merged())
    return model


def load_items(spec):
    path, _, w = spec.partition(":")
    items = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        p, text, *_ = line.split("\t")
        items.append((p, text))
    return items, float(w or 1.0)


@torch.no_grad()
def compute_mels(model, items, cache):
    if cache.exists():
        return torch.load(cache, weights_only=False)
    out = []
    for p, text in items:
        wav, sr = sf.read(p, dtype="float32")
        assert sr == 24000, p
        mel = model.mel_spec(torch.from_numpy(wav)[None].cuda())[0].t().half().cpu()  # (n, 100)
        out.append((mel, fc.tokenize(text)))
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, cache)
    return out


def batches(pools, frames_per_batch, max_samples):
    """Infinite generator of length-bucketed batches drawn from weighted pools."""
    weights = [w for _, w in pools]
    while True:
        pool = random.choices([p for p, _ in pools], weights=weights)[0]
        anchor = random.randrange(len(pool))
        n0 = pool[anchor][0].shape[0]
        # pick similar-length clips so padding is small
        cand = sorted(random.sample(range(len(pool)), min(len(pool), 64)),
                      key=lambda i: abs(pool[i][0].shape[0] - n0))
        batch = [pool[anchor]]
        for i in cand:
            if i == anchor:
                continue
            longest = max(x[0].shape[0] for x in batch + [pool[i]])
            if len(batch) >= max_samples or longest * (len(batch) + 1) > frames_per_batch:
                break
            batch.append(pool[i])
        yield batch


def collate(batch):
    lens = torch.tensor([m.shape[0] for m, _ in batch])
    mel = torch.zeros(len(batch), int(lens.max()), batch[0][0].shape[1])
    for i, (m, _) in enumerate(batch):
        mel[i, : m.shape[0]] = m.float()
    return mel, [t for _, t in batch], lens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", action="append", required=True, help="metadata.tsv[:weight]")
    ap.add_argument("--init", default=None, help="merged .pt to start from (default: Arabic base)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--frames", type=int, default=2400, help="mel frames per batch (~10.7 ms each)")
    ap.add_argument("--max-samples", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt-act", action="store_true", help="activation checkpointing (less memory, slower)")
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = fc.build_model(checkpoint_activations=args.ckpt_act)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=True), strict=True)
    else:
        fc.load_base_weights(model)
    model = model.cuda()

    pools = []
    for spec in args.data:
        items, w = load_items(spec)
        cache = Path("data/mel_cache") / (Path(spec.split(":")[0]).parent.name + ".pt")
        pools.append((compute_mels(model, items, cache), w))
        print(f"{spec}: {len(items)} clips, weight {w}")

    for p in model.parameters():
        p.requires_grad_(False)
    model.half()  # frozen base in fp16: half the memory, no per-step weight casts
    n_lora = inject_lora(model, args.rank, alpha=args.rank, dropout=0.05)
    model.cuda()
    emb = model.transformer.text_embed
    emb.float()  # trainable params must be fp32 for the GradScaler
    for p in emb.parameters():
        p.requires_grad_(True)
    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and (n.endswith(".A") or n.endswith(".B"))]
    emb_params = list(emb.parameters())
    print(f"LoRA layers {n_lora}; trainable {sum(p.numel() for p in lora_params + emb_params)/1e6:.1f}M")

    opt = torch.optim.AdamW([{"params": lora_params, "lr": args.lr},
                             {"params": emb_params, "lr": args.lr * 0.5}], weight_decay=0.01)
    warm = max(1, min(200, args.steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))))
    scaler = torch.amp.GradScaler()
    model.train()
    gen = batches(pools, args.frames, args.max_samples)
    t0, ema_loss = time.time(), None
    for step in range(1, args.steps + 1):
        for _ in range(args.accum):
            mel, text, lens = collate(next(gen))
            with torch.autocast("cuda", dtype=torch.float16):
                loss, _, _ = model(mel.cuda(), text=text, lens=lens.cuda())
            scaler.scale(loss / args.accum).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(lora_params + emb_params, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        if not math.isfinite(loss.item()):
            print(f"step {step}: non-finite loss, update skipped by GradScaler", flush=True)
        else:
            ema_loss = loss.item() if ema_loss is None else 0.98 * ema_loss + 0.02 * loss.item()
        if step % 25 == 0 or step == args.steps:
            el = time.time() - t0
            print(f"step {step}/{args.steps} loss {ema_loss:.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{el/step:.2f}s/step eta {el/step*(args.steps-step)/60:.0f}min "
                  f"mem {torch.cuda.max_memory_allocated()/2**30:.2f}GB", flush=True)
        if step % args.save_every == 0 or step == args.steps:
            torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
                       out / f"adapter_{step}.pt")
    merge_lora(model)
    model.float()
    model.transformer.checkpoint_activations = False
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / "merged.pt")
    print("saved", out / "merged.pt")


if __name__ == "__main__":
    main()
