"""
Configuración global del proyecto.
Lee variables de entorno desde .env
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


class Config:
    # Rutas base
    ROOT_PATH: str = str(Path(__file__).resolve().parents[2])
    DATA_PATH: str = os.getenv("DATA_PATH", "./data/")
    MODELS_PATH: str = os.getenv("MODELS_PATH", "./models_trained/")

    # Base de datos
    DB_HOST: str = os.getenv("DB_HOST", "localhost")
    DB_PORT: int = int(os.getenv("DB_PORT", "5432"))
    DB_NAME: str = os.getenv("DB_NAME", "recsys_db")
    DB_USER: str = os.getenv("DB_USER", "recsys_user")
    DB_PASSWORD: str = os.getenv("DB_PASSWORD", "recsys_pass")

    @classmethod
    def get_db_url(cls) -> str:
        return (
            f"postgresql://{cls.DB_USER}:{cls.DB_PASSWORD}"
            f"@{cls.DB_HOST}:{cls.DB_PORT}/{cls.DB_NAME}"
        )

    # Parámetros del modelo
    KNN_K: int = 40
    KNN_SIM_METRIC: str = "pearson_baseline"
    SVD_N_FACTORS: int = 100
    SVD_N_EPOCHS: int = 20
    SVD_LR: float = 0.005
    SVD_REG: float = 0.02
    RANDOM_STATE: int = 42

    # Cross-validation
    K_FOLDS: int = 5
    MIN_RATINGS: int = 5

    # API
    MAX_RECOMMENDATIONS: int = 50
    DEFAULT_N: int = 10
