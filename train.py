"""Train the LSTM on the preprocessed note sequences."""
import argparse
import pickle
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import MusicLSTM


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--notes", default="data/notes.pkl")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", default="checkpoints/model.pt")
    args = ap.parse_args()

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with open(args.notes, "rb") as f:
        songs = pickle.load(f)
    vocab = sorted({t for s in songs for t in s})
    stoi = {t: i for i, t in enumerate(vocab)}

    # Hold out whole pieces for validation, so no window is shared with training.
    order = torch.randperm(len(songs)).tolist()
    n_val = max(1, len(songs) // 10)

    def make_windows(indices):
        # Overlapping windows inside each piece; the target is the input shifted by one.
        windows = []
        for k in indices:
            ids = [stoi[t] for t in songs[k]]
            for i in range(0, len(ids) - args.seq_len, args.seq_len // 8):
                windows.append(ids[i : i + args.seq_len + 1])
        if not windows:
            raise SystemExit("Too little data: add more MIDI files or lower --seq-len.")
        return TensorDataset(torch.tensor(windows))

    train_set, val_set = make_windows(order[n_val:]), make_windows(order[:n_val])
    train_dl = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_dl = DataLoader(val_set, batch_size=args.batch_size)

    model = MusicLSTM(len(vocab)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()

    def run(loader, train):
        model.train(train)
        total, count = 0.0, 0
        with torch.set_grad_enabled(train):
            for (batch,) in loader:
                batch = batch.to(device)
                logits, _ = model(batch[:, :-1])
                loss = loss_fn(logits.flatten(0, 1), batch[:, 1:].flatten())
                if train:
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                total += loss.item() * len(batch)
                count += len(batch)
        return total / count

    print(f"vocab={len(vocab)} windows={len(train_set)} device={device}")
    best = float("inf")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        tr, va = run(train_dl, True), run(val_dl, False)
        print(f"epoch {epoch:3d}  train {tr:.3f}  val {va:.3f}", flush=True)
        if va < best:
            best = va
            seeds = [s[:16] for s in songs]
            torch.save({"model": model.state_dict(), "vocab": vocab, "seeds": seeds}, args.out)
    print(f"Best model saved to {args.out}")


if __name__ == "__main__":
    main()
