"""
Schemas Pydantic para validación de request/response.
"""
from pydantic import BaseModel, Field
from typing import List


class RecommendedItem(BaseModel):
    item_id: int = Field(..., description="ID del ítem recomendado")
    title: str = Field(..., description="Título de la película")
    predicted_rating: float = Field(
        ..., ge=1.0, le=5.0, description="Calificación predicha"
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "item_id": 50,
                "title": "Star Wars (1977)",
                "predicted_rating": 4.73,
            }
        }
    }


class RecommendationResponse(BaseModel):
    user_id: int = Field(..., description="ID del usuario")
    algorithm: str = Field(..., description="Algoritmo usado: knn o svd")
    variant: str = Field(..., description="Variante del algoritmo")
    n_recommendations: int = Field(..., description="Número de recomendaciones")
    recommendations: List[RecommendedItem]
