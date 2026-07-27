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
