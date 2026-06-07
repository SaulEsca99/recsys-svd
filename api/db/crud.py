"""
Operaciones CRUD para los modelos de base de datos.
"""
from sqlalchemy.orm import Session
from api.db.models import Rating, Prediction, ModelMetric


def get_ratings_by_user(db: Session, user_id: int):
    """Obtiene todos los ratings de un usuario."""
    return db.query(Rating).filter(Rating.user_id == user_id).all()


def create_prediction(
    db: Session,
    user_id: int,
    item_id: int,
    algorithm: str,
    pred_rating: float,
) -> Prediction:
    """Persiste una predicción en la base de datos."""
    pred = Prediction(
        user_id=user_id,
        item_id=item_id,
        algorithm=algorithm,
        pred_rating=pred_rating,
    )
    db.add(pred)
    db.commit()
    db.refresh(pred)
    return pred


def save_model_metrics(
    db: Session,
    algorithm: str,
    variant: str,
    rmse: float,
    mae: float,
    k_folds: int = 5,
) -> ModelMetric:
    """Guarda métricas de evaluación de un modelo."""
    metric = ModelMetric(
        algorithm=algorithm,
        variant=variant,
        rmse=rmse,
        mae=mae,
        k_folds=k_folds,
    )
    db.add(metric)
    db.commit()
    db.refresh(metric)
    return metric


def get_latest_metrics(db: Session, algorithm: str) -> ModelMetric:
    """Obtiene las métricas más recientes de un algoritmo."""
    return (
        db.query(ModelMetric)
        .filter(ModelMetric.algorithm == algorithm)
        .order_by(ModelMetric.computed_at.desc())
        .first()
    )
