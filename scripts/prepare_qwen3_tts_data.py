#!/usr/bin/env python3
"""Turn (audio, text) pairs into Qwen3-TTS training rows.

This is the one step that needs the upstream PyTorch package, because the
speech tokenizer and the speaker encoder are not ported to MLX. Run it in
its own environment:

    uv venv /tmp/qwen-tts-env && uv pip install --python /tmp/qwen-tts-env/bin/python qwen-tts
    /tmp/qwen-tts-env/bin/python scripts/prepare_qwen3_tts_data.py \\
        --model <local snapshot dir of Qwen/Qwen3-TTS-12Hz-0.6B-Base> \\
        --input raw.jsonl --output train.jsonl

Input: one JSON object per line with ``audio`` (path), ``text`` and
optionally ``ref_audio`` (default: the row's own audio) and ``language``.
Output: the same rows plus ``audio_codes`` (frames x 16, 12.5 frames/s)
and ``spk_emb`` (the speaker encoder's x-vector of ``ref_audio``).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="local Qwen3-TTS checkpoint directory")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-speaker", action="store_true", help="skip spk_emb")
    args = ap.parse_args()

    import librosa
    import torch
    from qwen_tts import Qwen3TTSModel, Qwen3TTSTokenizer
    from qwen_tts.core.models.modeling_qwen3_tts import mel_spectrogram

    rows = [json.loads(l) for l in open(args.input, encoding="utf-8") if l.strip()]
    codec = Qwen3TTSTokenizer.from_pretrained(
        str(Path(args.model) / "speech_tokenizer"), device_map=args.device)
    for start in range(0, len(rows), 16):
        chunk = rows[start:start + 16]
        enc = codec.encode([r["audio"] for r in chunk])
        for r, code in zip(chunk, enc.audio_codes):
            r["audio_codes"] = code.cpu().tolist()

    if not args.no_speaker:
        tts = Qwen3TTSModel.from_pretrained(args.model, device_map=args.device,
                                            torch_dtype=torch.float32)
        encoder = tts.model.speaker_encoder
        cache = {}
        for r in rows:
            ref = r.get("ref_audio") or r["audio"]
            if ref not in cache:
                wav, _ = librosa.load(ref, sr=24000, mono=True)
                mel = mel_spectrogram(torch.from_numpy(wav).unsqueeze(0), n_fft=1024,
                                      num_mels=128, sampling_rate=24000, hop_size=256,
                                      win_size=1024, fmin=0, fmax=12000).transpose(1, 2)
                with torch.no_grad():
                    emb = encoder(mel.to(args.device).to(next(encoder.parameters()).dtype))
                cache[ref] = emb[0].float().cpu().tolist()
            r["spk_emb"] = cache[ref]

    with open(args.output, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    frames = sum(len(r["audio_codes"]) for r in rows)
    print(f"wrote {len(rows)} rows, {frames} frames -> {args.output}")


if __name__ == "__main__":
    main()
