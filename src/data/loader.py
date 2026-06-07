"""
Módulo de carga del dataset MovieLens 100K.
"""
import pandas as pd
from pathlib import Path
from src.utils.logger import get_logger
from src.utils.config import Config

logger = get_logger(__name__)


class MovieLensLoader:
    """Carga y valida el dataset MovieLens 100K desde archivos locales."""

    RATINGS_COLS = ["user_id", "item_id", "rating", "timestamp"]
    ITEMS_COLS = [
        "item_id", "title", "release_date", "video_release",
        "imdb_url", *[f"genre_{i}" for i in range(19)],
    ]

    def __init__(self, data_path: str = None):
        self.data_path = Path(data_path or Config.DATA_PATH) / "raw"

    def load_ratings(self) -> pd.DataFrame:
        """
        Carga los ratings desde u.data.

        Returns:
            DataFrame con columnas [user_id, item_id, rating, timestamp]

        Raises:
            FileNotFoundError: si u.data no existe
            ValueError: si el dataset tiene inconsistencias
        """
        filepath = self.data_path / "u.data"
        if not filepath.exists():
            raise FileNotFoundError(
                f"Dataset no encontrado en {filepath}. "
                "Ejecuta: bash scripts/download_data.sh"
            )

        df = pd.read_csv(
            filepath,
            sep="\t",
            names=self.RATINGS_COLS,
            dtype={"user_id": int, "item_id": int, "rating": float, "timestamp": int},
        )

        self._validate_ratings(df)
        logger.info(
            f"Ratings cargados: {len(df):,} registros | "
            f"{df['user_id'].nunique()} usuarios | "
            f"{df['item_id'].nunique()} items"
        )
        return df

    def load_items(self) -> pd.DataFrame:
        """Carga info de películas desde u.item."""
        filepath = self.data_path / "u.item"
        df = pd.read_csv(
            filepath,
            sep="|",
            names=self.ITEMS_COLS,
            encoding="latin-1",
        )
        return df[["item_id", "title", "release_date"]]

    def load_users(self) -> pd.DataFrame:
        """Carga info de usuarios desde u.user."""
        filepath = self.data_path / "u.user"
        df = pd.read_csv(
            filepath,
            sep="|",
            names=["user_id", "age", "gender", "occupation", "zip_code"],
        )
        return df

    def _validate_ratings(self, df: pd.DataFrame) -> None:
        """Valida integridad del dataset."""
        assert df["rating"].between(1, 5).all(), "Ratings fuera de rango [1, 5]"
        assert df.isnull().sum().sum() == 0, "El dataset contiene valores nulos"
        assert len(df) == 100_000, (
            f"Se esperaban 100,000 ratings, se encontraron {len(df)}"
        )
        logger.info("✅ Validación del dataset: PASSED")
