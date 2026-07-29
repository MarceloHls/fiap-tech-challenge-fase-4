"""
Modelos Pydantic dos requests/responses da API.
O FastAPI usa essas classes para validar automaticamente o que chega em cada
endpoint (ex: rejeita requests com menos de 60 preços) e para gerar a
documentação interativa em /docs.
"""
from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    prices: list[float] = Field(
        ..., min_length=60,
        description="Últimos preços de fechamento, em ordem cronológica (mínimo 60).",
    )
    days_ahead: int = Field(
        default=1, ge=1, le=30,
        description="Quantos dias no futuro prever (previsão recursiva).",
    )


class PredictResponse(BaseModel):
    ticker: str
    predictions: list[float]


class PricesResponse(BaseModel):
    ticker: str
    prices: list[float] = Field(
        description="Últimos preços de fechamento, em ordem cronológica — prontos para usar em /predict."
    )


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class MetricsResponse(BaseModel):
    total_requests: int
    total_errors: int
    avg_latency_ms: float
    uptime_seconds: float
    cpu_percent: float
    memory_mb: float
