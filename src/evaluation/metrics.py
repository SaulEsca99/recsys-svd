"""
Métricas de evaluación para sistemas de recomendación.
"""
import numpy as np
import pandas as pd
from src.models.base import RecommenderModel
from src.utils.logger import get_logger

logger = get_logger(__name__)


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Root Mean Square Error.
    RMSE = sqrt(1/n * Σ(r_ui - r̂_ui)²)

    Penaliza más los errores grandes. Sensible a outliers.
    """
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Mean Absolute Error.
    MAE = 1/n * Σ|r_ui - r̂_ui|

    Más robusto a outliers que RMSE.
    Directamente interpretable en la escala de ratings.
    """
    return float(np.mean(np.abs(y_true - y_pred)))


def evaluate_model(
    model: RecommenderModel,
    df_test: pd.DataFrame,
) -> dict:
    """
    Evalúa un modelo sobre un conjunto de test.

    Args:
        model:   Modelo entrenado (KNN o SVD)
        df_test: DataFrame con columnas [user_id, item_id, rating]

    Returns:
        Dict con keys: rmse, mae, n_predictions, n_failed, coverage
    """
    y_true, y_pred = [], []
    n_failed = 0

    for _, row in df_test.iterrows():
        try:
            pred = model.predict(int(row["user_id"]), int(row["item_id"]))
            y_true.append(row["rating"])
            y_pred.append(pred)
        except Exception:
            n_failed += 1

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    coverage = len(y_true) / len(df_test) * 100

    results = {
        "rmse": compute_rmse(y_true, y_pred),
        "mae": compute_mae(y_true, y_pred),
        "n_predictions": len(y_true),
        "n_failed": n_failed,
        "coverage": round(coverage, 2),
    }

    logger.info(
        f"RMSE: {results['rmse']:.4f} | MAE: {results['mae']:.4f} | "
        f"Coverage: {results['coverage']}%"
    )
    return results
