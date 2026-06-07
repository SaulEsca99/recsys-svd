"""
ORM models para PostgreSQL.
"""
from sqlalchemy import (
    Column, Integer, Float, String, BigInteger,
    TIMESTAMP, CheckConstraint, ForeignKey, func,
)
from api.db.database import Base


class User(Base):
    __tablename__ = "users"

    user_id = Column(Integer, primary_key=True)
    age = Column(Integer)
    gender = Column(String(1))
    occupation = Column(String(50))
    zip_code = Column(String(10))


class Item(Base):
    __tablename__ = "items"

    item_id = Column(Integer, primary_key=True)
    title = Column(String(255))
    release_date = Column(String(50))
    genres = Column(String(500))


class Rating(Base):
    __tablename__ = "ratings"

    rating_id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.user_id"))
    item_id = Column(Integer, ForeignKey("items.item_id"))
    rating = Column(Float, nullable=False)
    timestamp = Column(BigInteger)
    created_at = Column(TIMESTAMP(timezone=True), server_default=func.now())

    __table_args__ = (
        CheckConstraint("rating >= 1 AND rating <= 5", name="rating_range"),
    )


class Prediction(Base):
    __tablename__ = "predictions"

    pred_id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.user_id"))
    item_id = Column(Integer, ForeignKey("items.item_id"))
    algorithm = Column(String(10), nullable=False)
    pred_rating = Column(Float, nullable=False)
    computed_at = Column(TIMESTAMP(timezone=True), server_default=func.now())

    __table_args__ = (
        CheckConstraint(
            "algorithm IN ('knn', 'svd')", name="algorithm_check"
        ),
    )


class ModelMetric(Base):
    __tablename__ = "model_metrics"

    metric_id = Column(Integer, primary_key=True, autoincrement=True)
    algorithm = Column(String(10), nullable=False)
    variant = Column(String(20))
    rmse = Column(Float, nullable=False)
    mae = Column(Float, nullable=False)
    k_folds = Column(Integer, default=5)
    computed_at = Column(TIMESTAMP(timezone=True), server_default=func.now())
