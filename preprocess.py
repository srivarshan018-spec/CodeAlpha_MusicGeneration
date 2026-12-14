"""Turn MIDI files (or music21's built-in Bach pieces) into note sequences."""
import argparse
import pickle
from pathlib import Path

from music21 import chord, converter, corpus, note


def tokens_from_score(score):
    """Melody of the top part as 'pitch|duration' tokens ('R' is a rest).

    Every piece is moved to C major / A minor, so the model has far fewer
    patterns to learn.
    """
    key = score.analyze("key")
    target = 60 if key.mode == "major" else 69  # C or A
    shift = (target - key.tonic.pitchClass + 6) % 12 - 6
    part = score.parts[0] if score.parts else score

    tokens = []
    for el in part.flatten().notesAndRests:
        if el.duration.isGrace:
            continue
        # Snap to a 16th-note grid and cap at a whole note.
        dur = min(max(round(float(el.duration.quarterLength) * 4) / 4, 0.25), 4.0)
        if isinstance(el, note.Rest):
            name = "R"
        elif isinstance(el, chord.Chord):
            name = str(max(p.midi for p in el.pitches) + shift)
        else:
            name = str(el.pitch.midi + shift)
        tokens.append(f"{name}|{dur}")
    return tokens


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", help="folder of .mid files; omit to use Bach from music21")
    ap.add_argument("--limit", type=int, default=400, help="max number of pieces")
    ap.add_argument("--out", default="data/notes.pkl")
    args = ap.parse_args()

    if args.data:
        files = sorted(p for p in Path(args.data).rglob("*") if p.suffix.lower() in (".mid", ".midi"))
    else:
        files = corpus.getComposer("bach")

    songs = []
    for path in files:
        if len(songs) >= args.limit:
            break
        try:
            toks = tokens_from_score(converter.parse(path))
        except Exception as exc:  # skip broken files, keep going
            print(f"skipped {path}: {exc}")
            continue
        if toks:
            songs.append(toks)

    if not songs:
        raise SystemExit("No usable music found. Check the --data folder.")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(songs, f)
    print(f"Saved {len(songs)} pieces, {sum(map(len, songs))} events to {args.out}")


if __name__ == "__main__":
    main()
