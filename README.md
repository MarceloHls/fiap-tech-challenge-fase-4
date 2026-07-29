# Previsão de Preços de Ações com LSTM — PETR4.SA

Tech Challenge Fase 4 (Machine Learning Engineering — Pós Tech). Pipeline completa: coleta de dados históricos, treino de um modelo LSTM, exportação do modelo e uma API para servir previsões, com monitoramento básico.

Ativo escolhido: **PETR4.SA** (Petrobras, via Yahoo Finance / `yfinance`).

## Como o projeto funciona (visão geral)

```
yfinance (dados históricos) → pré-processamento → treino LSTM (PyTorch)
        → modelo salvo em model/ → FastAPI carrega o modelo → /predict
```

1. **Coleta**: `train_model.py` baixa o histórico diário de fechamento da PETR4.SA desde 2018 usando `yfinance`.
2. **Pré-processamento**: os preços são normalizados (0–1) com `MinMaxScaler` e organizados em janelas deslizantes de **60 dias** — o modelo usa os últimos 60 fechamentos para prever o próximo.
3. **Modelo**: uma rede LSTM de 2 camadas (PyTorch) + camada densa final, treinada com early stopping (interrompe o treino quando o erro de validação para de melhorar).
4. **Avaliação**: métricas calculadas no conjunto de teste (20% mais recente da série, nunca visto no treino).
5. **Deploy**: o modelo treinado (`model/lstm_model.pt`) e o scaler (`model/scaler.pkl`) são carregados por uma API em FastAPI, que expõe `/predict`.
6. **Monitoramento**: um middleware mede o tempo de cada requisição e conta erros; tudo fica disponível no endpoint `/metrics`.

> **Por que PyTorch e não TensorFlow?** A ideia original era usar Keras/TensorFlow (como sugerido no enunciado), mas o ambiente de desenvolvimento usado aqui tinha uma CPU sem suporte a instruções AVX, que os pacotes oficiais do TensorFlow exigem (o processo quebrava ao importar a biblioteca). PyTorch funciona normalmente nesse tipo de CPU, então a rede LSTM foi implementada com `torch.nn.LSTM`. A arquitetura e o pipeline são equivalentes ao que seria feito em Keras.

### Métricas obtidas (conjunto de teste, ~426 amostras)

| Métrica | Valor |
|---|---|
| MAE  | ≈ R$ 1,38 |
| RMSE | ≈ R$ 2,01 |
| MAPE | ≈ 3,69% |

(valores em `model/metrics.json`, gerados automaticamente a cada treino)

## Estrutura do repositório

```
train_model.py       # script de treino: coleta, pré-processamento, treino, avaliação, exportação
app/
  model_def.py        # definição da arquitetura LSTM (compartilhada entre treino e API)
  schemas.py           # modelos de request/response (Pydantic)
  main.py               # API FastAPI: /predict, /health, /metrics
model/
  lstm_model.pt         # pesos do modelo treinado
  scaler.pkl              # MinMaxScaler ajustado nos dados de treino
  metrics.json             # métricas do último treino
Dockerfile
docker-compose.yml
requirements.txt
```

## Rodando localmente

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# (opcional) re-treinar o modelo do zero
python train_model.py

# subir a API
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

A documentação interativa (Swagger) fica em `http://localhost:8000/docs`.

## Rodando com Docker

```bash
docker compose up --build
```

A API sobe em `http://localhost:8000`. O `Dockerfile` instala as dependências, copia o código e o modelo já treinado (não é necessário treinar dentro do container).

> Para escalar horizontalmente: `docker compose up --scale api=3 --build` sobe 3 réplicas do serviço (usar um load balancer, como Nginx ou Traefik, na frente para distribuir as requisições entre elas).

## Endpoints da API

### `GET /prices`
Endpoint utilitário: busca no Yahoo Finance os últimos preços de fechamento da PETR4.SA, já no formato aceito pelo `/predict`. Útil para testar a API sem precisar baixar dados manualmente.

```bash
curl "http://localhost:8000/prices?days=60"
```

Parâmetro `days` (opcional, padrão 60, mínimo 60, máximo 500).

### `POST /predict`
Recebe os últimos preços de fechamento (mínimo 60, em ordem cronológica) e devolve a previsão para os próximos dias.

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"prices": [42.1, 42.3, ... 60 valores no total], "days_ahead": 5}'
```

Dica: dá para encadear os dois comandos e testar tudo com dados reais em uma linha:
```bash
curl -s "http://localhost:8000/prices?days=60" \
  | jq '{prices: .prices, days_ahead: 5}' \
  | curl -s -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @-
```

Resposta:
```json
{"ticker": "PETR4.SA", "predictions": [39.05, 38.82, 38.47, 38.06, 37.63]}
```

`days_ahead` (opcional, padrão 1, máximo 30): a previsão é recursiva — cada preço previsto entra na janela para prever o dia seguinte, então o erro tende a crescer quanto mais dias à frente.

### `GET /health`
Retorna `{"status": "ok", "model_loaded": true}` — usado para verificar se a API está no ar e o modelo foi carregado.

### `GET /metrics`
Monitoramento básico da API em produção:
```json
{
  "total_requests": 3,
  "total_errors": 0,
  "avg_latency_ms": 68.2,
  "uptime_seconds": 28.4,
  "cpu_percent": 0.0,
  "memory_mb": 358.0
}
```
Cada requisição também é logada no console (método, rota, latência, se houve erro), o que facilita acompanhar a API rodando em produção (ex: via `docker logs`).
