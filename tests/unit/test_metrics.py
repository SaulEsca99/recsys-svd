"""
Pruebas unitarias para las métricas de evaluación.
Ejecutar con: pytest tests/unit/test_metrics.py -v
"""
import pytest
import numpy as np
from src.evaluation.metrics import compute_rmse, compute_mae


class TestComputeRMSE:

    def test_perfect_predictions(self):
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        assert compute_rmse(y, y) == pytest.approx(0.0)

    def test_known_value(self):
        y_true = np.array([3.0, 3.0, 3.0, 3.0])
        y_pred = np.array([2.0, 2.0, 2.0, 2.0])
        # Todos los errores son 1.0, RMSE = 1.0
        assert compute_rmse(y_true, y_pred) == pytest.approx(1.0)

    def test_returns_float(self):
        y = np.array([1.0, 5.0])
        assert isinstance(compute_rmse(y, y), float)

    def test_penalizes_large_errors(self):
        """RMSE debe ser > MAE cuando hay errores grandes."""
        y_true = np.array([1.0, 5.0])
        y_pred = np.array([1.0, 1.0])
        rmse = compute_rmse(y_true, y_pred)
        mae = compute_mae(y_true, y_pred)
        assert rmse > mae


class TestComputeMAE:

    def test_perfect_predictions(self):
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        assert compute_mae(y, y) == pytest.approx(0.0)

    def test_known_value(self):
        y_true = np.array([3.0, 3.0, 3.0])
        y_pred = np.array([1.0, 1.0, 1.0])
        assert compute_mae(y_true, y_pred) == pytest.approx(2.0)

    def test_returns_float(self):
        y = np.array([2.0, 4.0])
        assert isinstance(compute_mae(y, y), float)

    def test_symmetric(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([2.0, 3.0, 4.0])
        assert compute_mae(y_true, y_pred) == compute_mae(y_pred, y_true)
