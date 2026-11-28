"""Shared helpers: build the Arabic F5-TTS model with a Hassaniya-extended vocab.

The base checkpoint (IbrahimSalah/Arabic-F5-TTS-v2) has no 'گ' (Hassaniya g).
We append it to the vocab and initialise its embedding from 'ق', which Hassaniya
very often pronounces as g.
"""
from pathlib import Path

import torch
from omegaconf import OmegaConf

from f5_tts.model import CFM, DiT
from f5_tts.model.utils import convert_char_to_pinyin, get_tokenizer

ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = ROOT / "models" / "arabic-f5-v2"
BASE_CKPT = BASE_DIR / "model_547500_8_18.pt"
BASE_CFG = BASE_DIR / "F5TTS_Base_8_18.yaml"
VOCAB = ROOT / "models" / "vocab_hassaniya.txt"
NEW_CHARS = {"گ": "ق"}  # new char -> char whose embedding initialises it

# '؛' is the last vocab.txt entry but has no trained embedding row in the base checkpoint.
CHAR_MAP = {"ی": "ي", "ک": "ك", "ڭ": "گ", "ـ": "", "؛": "،"}

MEL = dict(n_fft=1024, hop_length=256, win_length=1024, n_mel_channels=100,
           target_sample_rate=24000, mel_spec_type="vocos")


def _patch_conv_pos_embed():
    """cuDNN's fp16 grouped Conv1d (k=31, groups=16) returns NaN on Turing GPUs
    (seen on a T1200, CUDA 12.1). Run this one module in fp32 always."""
    from f5_tts.model.modules import ConvPositionEmbedding

    if getattr(ConvPositionEmbedding, "_fp32_patched", False):
        return
    orig = ConvPositionEmbedding.forward

    def forward(self, x, mask=None):
        dtype = x.dtype
        if next(self.parameters()).dtype != torch.float32:
            self.float()
        with torch.autocast("cuda", enabled=False):
            return orig(self, x.float(), mask).to(dtype)

    ConvPositionEmbedding.forward = forward
    ConvPositionEmbedding._fp32_patched = True


_patch_conv_pos_embed()


def norm_text(t: str) -> str:
    return " ".join("".join(CHAR_MAP.get(c, c) for c in t).split())


def tokenize(text: str) -> list[str]:
    return convert_char_to_pinyin([norm_text(text)])[0]


def ensure_vocab() -> Path:
    base = (BASE_DIR / "vocab.txt").read_text(encoding="utf-8").split("\n")
    if base and base[-1] == "":
        base = base[:-1]
    if not VOCAB.exists():
        VOCAB.write_text("\n".join(base + [c for c in NEW_CHARS if c not in base]) + "\n", encoding="utf-8")
    return VOCAB


def build_model(checkpoint_activations=False) -> CFM:
    arch = OmegaConf.to_container(OmegaConf.load(BASE_CFG).model.arch)
    arch["checkpoint_activations"] = checkpoint_activations
    vocab_map, vocab_size = get_tokenizer(str(ensure_vocab()), "custom")
    return CFM(
        transformer=DiT(**arch, text_num_embeds=vocab_size, mel_dim=MEL["n_mel_channels"]),
        mel_spec_kwargs=MEL,
        vocab_char_map=vocab_map,
    )


def load_base_weights(model: CFM) -> CFM:
    """Load EMA weights of the Arabic checkpoint, growing the text embedding for new chars."""
    ck = torch.load(BASE_CKPT, map_location="cpu", weights_only=True)
    sd = {k.replace("ema_model.", ""): v for k, v in ck["ema_model_state_dict"].items()
          if k not in ("initted", "step")}
    for k in ("mel_spec.mel_stft.mel_scale.fb", "mel_spec.mel_stft.spectrogram.window"):
        sd.pop(k, None)
    key = "transformer.text_embed.text_embed.weight"
    old = sd[key]
    new = model.transformer.text_embed.text_embed.weight.detach().clone()
    new[: old.shape[0]] = old
    vmap = model.vocab_char_map
    for c, src in NEW_CHARS.items():
        new[vmap[c] + 1] = old[vmap[src] + 1]  # +1: row 0 is the filler token
    sd[key] = new
    model.load_state_dict(sd, strict=True)
    return model


def load_finetuned(path, device="cuda", dtype=torch.float32) -> CFM:
    """Load a merged fine-tuned checkpoint saved by train_lora.py."""
    model = build_model()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.to(device, dtype).eval()
