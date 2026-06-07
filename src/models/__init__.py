"""
src/models/__init__.py
Solo exporta el motor SVD.
"""
from .svd_engine import SVDRecommender

__all__ = ["SVDRecommender"]
