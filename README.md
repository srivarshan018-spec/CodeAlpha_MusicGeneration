# Music Generation with AI (LSTM)

An LSTM that learns melody patterns from MIDI music and composes new melodies.

## Setup

    python -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## Run

    python preprocess.py                  # Bach pieces bundled with music21
    python train.py                      # 40 epochs; a GPU is faster
    python generate.py --length 200

The result is saved to `output/generated.mid` and `output/generated.wav`.

## Use your own data (jazz, classical, etc.)

    python preprocess.py --data path/to/midi_folder
    python train.py

## How it works

1. **Data**: MIDI files, or the Bach corpus in `music21`.
2. **Preprocessing**: the top part of each piece is transposed to C major / A minor and becomes a sequence of `pitch|duration` tokens.
3. **Model**: embedding, 2-layer LSTM, linear layer predicting the next token.
4. **Training**: cross-entropy loss; the checkpoint with the best validation loss is kept.
5. **Generation**: top-k temperature sampling, then export to MIDI and WAV.

Lower `--temperature` gives safer, more repetitive music; higher gives more surprising music.

An example result is in `sample/generated.mid`.
