"""Generate new music with the trained model and save it as MIDI and WAV."""
import argparse
import random
import wave
from pathlib import Path

import numpy as np
import torch
from music21 import note, stream, tempo

from model import MusicLSTM


def sample(model, ids, length, temperature, top_k):
    model.eval()
    out = []
    x, state = torch.tensor([ids]), None
    with torch.no_grad():
        for _ in range(length):
            logits, state = model(x, state)
            values, index = torch.topk(logits[0, -1] / temperature, min(top_k, logits.shape[-1]))
            nxt = index[torch.multinomial(values.softmax(0), 1)].item()
            out.append(nxt)
            x = torch.tensor([[nxt]])
    return out


def parse(token):
    name, dur = token.split("|")
    return ([] if name == "R" else [int(name)]), float(dur)


def save_midi(tokens, path, bpm):
    part = stream.Stream()
    part.append(tempo.MetronomeMark(number=bpm))
    for token in tokens:
        pitches, dur = parse(token)
        if not pitches:
            el = note.Rest()
        else:
            el = note.Note(pitches[0])
        el.duration.quarterLength = dur
        part.append(el)
    part.write("midi", fp=path)


def save_wav(tokens, path, bpm, rate=22050):
    """Simple built-in synthesizer, so no soundfont is needed."""
    chunks = []
    for token in tokens:
        pitches, dur = parse(token)
        n = int(rate * dur * 60 / bpm)
        t = np.arange(n) / rate
        tone = np.zeros(n)
        for p in pitches:
            f = 440 * 2 ** ((p - 69) / 12)
            tone += np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t)
        fade = np.minimum(1, np.minimum(t / 0.01, (n / rate - t) / 0.05))
        chunks.append(tone * fade * np.exp(-1.5 * t))
    audio = np.concatenate(chunks)
    audio = (audio / max(np.abs(audio).max(), 1e-9) * 0.8 * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(audio.tobytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="checkpoints/model.pt")
    ap.add_argument("--length", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--bpm", type=int, default=90)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out", default="output/generated")
    args = ap.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)

    ckpt = torch.load(args.model, map_location="cpu", weights_only=True)
    vocab = ckpt["vocab"]
    model = MusicLSTM(len(vocab))
    model.load_state_dict(ckpt["model"])

    stoi = {t: i for i, t in enumerate(vocab)}
    prompt = [stoi[t] for t in random.choice(ckpt["seeds"])]
    tokens = [vocab[i] for i in sample(model, prompt, args.length, args.temperature, args.top_k)]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save_midi(tokens, f"{args.out}.mid", args.bpm)
    save_wav(tokens, f"{args.out}.wav", args.bpm)
    print(f"Saved {args.out}.mid and {args.out}.wav")


if __name__ == "__main__":
    main()
