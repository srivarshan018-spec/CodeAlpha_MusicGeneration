"""LSTM that predicts the next musical event."""
from torch import nn


class MusicLSTM(nn.Module):
    def __init__(self, vocab_size, embed=128, hidden=256, layers=2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed)
        self.lstm = nn.LSTM(embed, hidden, layers, batch_first=True, dropout=0.3)
        self.out = nn.Linear(hidden, vocab_size)

    def forward(self, x, state=None):
        h, state = self.lstm(self.embed(x), state)
        return self.out(h), state
