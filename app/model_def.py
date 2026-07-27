import torch.nn as nn

TICKER = "PETR4.SA"
WINDOW_SIZE = 60  # dias de histórico usados para prever o próximo dia


class LSTMModel(nn.Module):
    """Rede LSTM de 2 camadas para prever o próximo preço de fechamento."""

    def __init__(self, hidden_size: int = 50, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        last_step = out[:, -1, :]
        return self.fc(self.dropout(last_step))
