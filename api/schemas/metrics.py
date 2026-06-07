"""
Schemas Pydantic para métricas del modelo SVD.
"""
from pydantic import BaseModel, Field
from typing import Optional


class MetricsResponse(BaseModel):
    algorithm: str = Field(..., description="Algoritmo evaluado")
    rmse: float = Field(..., description="RMSE sobre el conjunto de entrenamiento")
    mae: float  = Field(..., description="MAE sobre el conjunto de entrenamiento")
    k_factors: Optional[int] = Field(None, description="Factores latentes k")
