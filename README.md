# Hassaniya TTS — NAIB challenge

Source code for a text-to-speech model fine-tuned to read, in Hassaniya, the speech of the founding
president Mokhtar Ould Daddah (المختار ولد داداه).

**Model and recording:** https://huggingface.co/hexnd/hassaniya-f5-tts-naib

## Method
1. Base: [Arabic-F5-TTS-v2](https://huggingface.co/IbrahimSalah/Arabic-F5-TTS-v2) (F5-TTS, 353M parameters). Added the letter گ, initialised from ق.
2. Stage 1 (500 steps): LoRA rank 32 + text embedding, on 3.8 h of [MauriAI Hassaniya Read Speech](https://huggingface.co/datasets/MauriAI-lab/hassaniya-read-speech-v1).
3. Stage 2 (100 steps): LoRA rank 16 on 17 clips of the original speech (music removed with Demucs), mixed with the Hassaniya data.
4. Synthesis: several takes per segment, prompted with a different clip of the same voice. The best take is chosen by Hassaniya Whisper character error rate and WavLM voice similarity; weak segments are regenerated. Takes are placed at the original timing.

## Run (T4 GPU)
```bash
pip install demucs librosa soundfile
python scripts/prepare_voice.py speech.mp4   # your copy of the speech video
bash run_all.sh                              # result in out/final/
```
The audio is not included. Demucs and generation are not bit-exact, so a rerun gives a similar, not identical, recording.

## Limitations
- **Stage 2 trains on clips of the same sentences the model then reads**, so this does not show how well it reads unseen text.
- Takes are selected with an imperfect Hassaniya ASR. Aligning the text to the clips was partly a guess (notably `seg_001`).
- The recording is synthetic, not an authentic recording of the president.

## Licences
Non-commercial: the base model is under fair-noncommercial-research, the dataset under CC BY-NC 4.0.
