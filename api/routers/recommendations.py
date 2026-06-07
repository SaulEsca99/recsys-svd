"""
api/routers/recommendations.py
================================
Endpoint de recomendaciones — solo SVD.
"""

from fastapi import APIRouter, HTTPException, Query, Request
from api.schemas.recommendation import RecommendationResponse
from api.services.recommender_service import RecommenderService

router = APIRouter()


@router.get(
    "/{user_id}",
    response_model=RecommendationResponse,
    summary="Top-N recomendaciones para un usuario",
    description=(
        "Genera las **top-N recomendaciones** usando SVD (NumPy puro). "
        "Excluye ítems que el usuario ya calificó."
    ),
)
async def get_recommendations(
    user_id: int,
    request: Request,
    n: int = Query(
        default=10, ge=1, le=50,
        description="Número de recomendaciones (1–50)",
    ),
):
    """
    - **user_id**: ID del usuario (1–943 en MovieLens 100K)
    - **n**: Cantidad de recomendaciones (máx. 50)
    """
    model_data = request.app.state.model
    if model_data is None:
        raise HTTPException(
            status_code=503,
            detail="Modelo no disponible. Ejecuta: python scripts/train_svd.py",
        )

    service = RecommenderService(model_data)

    try:
        result = service.get_recommendations(user_id=user_id, n=n)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return result
