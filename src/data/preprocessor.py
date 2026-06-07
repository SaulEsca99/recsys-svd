"""
Preprocesamiento y normalización de ratings.
"""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
import joblib
from pathlib import Path
from src.utils.logger import get_logger

logger = get_logger(__name__)


class RatingsPreprocessor:
    """
    Preprocesa la matriz de ratings usuario-ítem.

    Transformaciones aplicadas:
    1. Filtrado de usuarios con < min_ratings interacciones (cold-start mitigation)
    2. Normalización por media de usuario (user mean centering)
    3. Construcción de la matriz sparse usuario-ítem
    """

    def __init__(self, min_ratings: int = 5):
        self.min_ratings = min_ratings
        self.user_means_ = None    # Media de rating por usuario
        self.user_id_map_ = None   # Mapeo user_id -> índice matricial
        self.item_id_map_ = None   # Mapeo item_id -> índice matricial

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Filtra, aprende estadísticas y normaliza.

        Args:
            df: DataFrame con columnas [user_id, item_id, rating]

        Returns:
            DataFrame normalizado con columna 'rating_norm'
        """
        logger.info("Iniciando preprocesamiento...")

        # 1. Filtrar usuarios con muy pocos ratings (cold-start)
        counts = df.groupby("user_id")["rating"].count()
        valid_users = counts[counts >= self.min_ratings].index
        df_filtered = df[df["user_id"].isin(valid_users)].copy()
        removed = len(df) - len(df_filtered)
        logger.info(
            f"  Usuarios filtrados (< {self.min_ratings} ratings): "
            f"{removed:,} registros removidos"
        )

        # 2. Calcular media de rating por usuario
        self.user_means_ = (
            df_filtered.groupby("user_id")["rating"].mean().rename("user_mean")
        )

        # 3. Normalizar: rating - media_usuario
        df_filtered = df_filtered.merge(self.user_means_, on="user_id", how="left")
        df_filtered["rating_norm"] = df_filtered["rating"] - df_filtered["user_mean"]

        # 4. Construir mapeos de índices
        users = sorted(df_filtered["user_id"].unique())
        items = sorted(df_filtered["item_id"].unique())
        self.user_id_map_ = {uid: i for i, uid in enumerate(users)}
        self.item_id_map_ = {iid: i for i, iid in enumerate(items)}

        density = (
            len(df_filtered)
            / (df_filtered["user_id"].nunique() * df_filtered["item_id"].nunique())
            * 100
        )
        logger.info(
            f"  Shape final: {df_filtered['user_id'].nunique()} usuarios × "
            f"{df_filtered['item_id'].nunique()} items"
        )
        logger.info(f"  Densidad de la matriz: {density:.2f}%")
        return df_filtered

    def build_user_item_matrix(self, df: pd.DataFrame) -> csr_matrix:
        """
        Construye la matriz dispersa usuario-ítem con ratings normalizados.

        Args:
            df: DataFrame procesado con columnas [user_id, item_id, rating_norm]

        Returns:
            Matriz sparse (CSR) de forma (n_users, n_items)
        """
        rows = df["user_id"].map(self.user_id_map_)
        cols = df["item_id"].map(self.item_id_map_)
        data = df["rating_norm"].values

        matrix = csr_matrix(
            (data, (rows, cols)),
            shape=(len(self.user_id_map_), len(self.item_id_map_)),
        )
        logger.info(
            f"Matriz usuario-ítem construida: {matrix.shape} | NNZ: {matrix.nnz:,}"
        )
        return matrix

    def save(self, path: str) -> None:
        """Serializa el preprocesador para uso en inferencia."""
        joblib.dump(self, path)
        logger.info(f"Preprocesador guardado en {path}")

    @classmethod
    def load(cls, path: str) -> "RatingsPreprocessor":
        """Carga un preprocesador serializado."""
        return joblib.load(path)
