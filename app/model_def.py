"""
Define a arquitetura da rede LSTM.
Fica em um módulo separado porque tanto o treino (train_model.py) quanto a API
(app/main.py) precisam construir exatamente a mesma arquitetura: o treino para
treinar os pesos, a API para recriar o modelo e carregar esses pesos na inferência.
"""
import torch.nn as nn

TICKER = "PETR4.SA"
WINDOW_SIZE = 60  # dias de histórico usados para prever o próximo dia


class LSTMModel(nn.Module):
    """Rede LSTM de 2 camadas para prever o próximo preço de fechamento."""

    def __init__(self, hidden_size: int = 50, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        # nn.LSTM já empilha `num_layers` camadas LSTM internamente e aplica dropout
        # entre elas. input_size=1 porque só usamos 1 feature (preço de fechamento).
        # batch_first=True deixa o formato dos tensores como (lote, tempo, features).
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )
        # dropout extra antes da camada final, para reduzir overfitting
        self.dropout = nn.Dropout(dropout)
        # camada densa que transforma o estado oculto (hidden_size) em 1 número: o preço previsto
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x tem shape (lote, 60, 1) — 60 preços de entrada por amostra
        out, _ = self.lstm(x)          # out: saída da LSTM em cada um dos 60 passos de tempo
        last_step = out[:, -1, :]        # ficamos só com a saída do último dia (resume toda a janela)
        return self.fc(self.dropout(last_step))  # projeta para 1 valor: o preço previsto (ainda normalizado)
