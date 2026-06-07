"""
recommender_service.py
======================
Lógica de negocio: toma el modelo SVD cargado y genera recomendaciones.
Sin APIs externas — todo local.
"""

import numpy as np
from src.utils.logger import get_logger
from api.schemas.recommendation import RecommendationResponse, RecommendedItem

logger = get_logger(__name__)


class RecommenderService:
    """Interfaz entre la capa API y el modelo SVD."""

    def __init__(self, model_data: dict):
        """
        Parameters
        ----------
        model_data : dict devuelto por load_svd_model()
        """
        self.R_hat        = model_data["R_hat"]
        self.R_original   = model_data["R_original"]
        self.user_map     = model_data["user_map"]
        self.item_map_inv = model_data["item_map_inv"]
        self.item_titles  = model_data["item_titles"]

    def get_recommendations(
        self,
        user_id: int,
        n: int = 10,
    ) -> RecommendationResponse:
        """
        Top-N recomendaciones para user_id.

        Excluye ítems ya calificados por el usuario.
        Predicciones tomadas directamente de R̂ (ya desnormalizadas).
        """
        if user_id not in self.user_map:
            raise KeyError(f"Usuario {user_id} no encontrado.")

        user_idx  = self.user_map[user_id]
        pred_row  = self.R_hat[user_idx, :].copy()
        seen_mask = self.R_original[user_idx, :] != 0

        # Excluir ítems ya vistos
        pred_row[seen_mask] = -np.inf

        top_indices = np.argsort(pred_row)[::-1][:n]

        recommendations = []
        for col_idx in top_indices:
            if pred_row[col_idx] == -np.inf:
                break
            item_id = self.item_map_inv[int(col_idx)]
            title   = self.item_titles.get(item_id, f"Ítem #{item_id}")
            rating  = float(pred_row[col_idx])
            recommendations.append(
                RecommendedItem(
                    item_id          = item_id,
                    title            = title,
                    predicted_rating = round(rating, 4),
                )
            )

        return RecommendationResponse(
            user_id           = user_id,
            algorithm         = "svd",
            variant           = "matrix_factorization",
            n_recommendations = len(recommendations),
            recommendations   = recommendations,
        )
