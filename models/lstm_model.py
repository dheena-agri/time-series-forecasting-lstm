import torch
import torch.nn as nn

class LSTMForecast(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.lstm = nn.LSTM(
            n_features,
            hidden_size=128,
            num_layers=2,
            dropout=0.3,
            batch_first=True
        )
        self.fc = nn.Linear(128, 12)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1])
