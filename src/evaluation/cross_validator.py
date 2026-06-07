"""
Validación cruzada k-fold para comparar KNN vs SVD.
"""
import numpy as np
from typing import Type
from src.models.base import RecommenderModel
from src.data.splitter import MovieLensSplitter
from src.evaluation.metrics import evaluate_model
from src.utils.logger import get_logger

logger = get_logger(__name__)


def run_cross_validation(
    model_class: Type[RecommenderModel],
    model_kwargs: dict,
    data_path: str,
    k: int = 5,
) -> dict:
    """
    Ejecuta validación cruzada k-fold.

    Args:
        model_class:  Clase del modelo (KNNRecommender o SVDRecommender)
        model_kwargs: Argumentos del constructor del modelo
        data_path:    Ruta al dataset
        k:            Número de folds (default: 5)

    Returns:
        Dict con métricas promedio, desviación estándar y resultados por fold
    """
    splitter = MovieLensSplitter(data_path)
    fold_results = []

    for fold_idx, (df_train, df_test) in enumerate(
        splitter.get_kfold_splits(k), 1
    ):
        logger.info("=" * 50)
        logger.info(f"FOLD {fold_idx}/{k}")

        model = model_class(**model_kwargs)
        model.train(df_train)
        metrics = evaluate_model(model, df_test)
        metrics["fold"] = fold_idx
        fold_results.append(metrics)

        logger.info(
            f"Fold {fold_idx}: RMSE={metrics['rmse']:.4f} | MAE={metrics['mae']:.4f}"
        )

    rmse_vals = [r["rmse"] for r in fold_results]
    mae_vals = [r["mae"] for r in fold_results]

    summary = {
        "rmse_mean": np.mean(rmse_vals),
        "rmse_std": np.std(rmse_vals),
        "mae_mean": np.mean(mae_vals),
        "mae_std": np.std(mae_vals),
        "rmse_min": np.min(rmse_vals),
        "rmse_max": np.max(rmse_vals),
        "folds": fold_results,
    }

    logger.info("=" * 50)
    logger.info(f"RESULTADO FINAL ({k}-fold CV):")
    logger.info(f"  RMSE: {summary['rmse_mean']:.4f} ± {summary['rmse_std']:.4f}")
    logger.info(f"  MAE:  {summary['mae_mean']:.4f}  ± {summary['mae_std']:.4f}")

    return summary
