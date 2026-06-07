"""
Entrena y serializa todos los modelos.
Ejecutar ANTES de levantar la API.
Uso: python scripts/train_models.py
"""
import sys
from pathlib import Path

# Asegurar que src/ esté en el path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.loader import MovieLensLoader
from src.models.knn_model import KNNRecommender
from src.models.svd_model import SVDRecommender
from src.utils.config import Config
from src.utils.logger import get_logger

logger = get_logger(__name__)
MODELS_PATH = Path(Config.MODELS_PATH)
MODELS_PATH.mkdir(parents=True, exist_ok=True)


def main():
    loader = MovieLensLoader(Config.DATA_PATH)
    df_train = loader.load_ratings()

    # ── KNN User-Based ───────────────────────────────────────────────
    logger.info("Entrenando KNN User-Based...")
    knn_user = KNNRecommender(
        variant="user_based", k=40, sim_metric="pearson_baseline"
    )
    knn_user.train(df_train)
    knn_user.save(MODELS_PATH / "knn_user_based.pkl")

    # ── KNN Item-Based ───────────────────────────────────────────────
    logger.info("Entrenando KNN Item-Based...")
    knn_item = KNNRecommender(
        variant="item_based", k=40, sim_metric="pearson_baseline"
    )
    knn_item.train(df_train)
    knn_item.save(MODELS_PATH / "knn_item_based.pkl")

    # ── SVD ──────────────────────────────────────────────────────────
    logger.info("Entrenando SVD...")
    svd = SVDRecommender(n_factors=100, n_epochs=20, random_state=42)
    svd.train(df_train)
    svd.save(MODELS_PATH / "svd_model.pkl")

    logger.info("\n✅ Todos los modelos entrenados y guardados:")
    for f in MODELS_PATH.glob("*.pkl"):
        size_mb = f.stat().st_size / 1_024 / 1_024
        logger.info(f"  {f.name}: {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
