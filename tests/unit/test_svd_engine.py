"""
tests/unit/test_svd_engine.py
==============================
Pruebas unitarias del motor SVD implementado desde cero con NumPy.
Verifican cada función del algoritmo según context.md.

Ejecutar con:
    pytest tests/unit/test_svd_engine.py -v
"""
import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.models.svd_engine import (
    normalize_ratings,
    compute_svd_manual,
    truncate_svd,
    reconstruct,
    get_top_n_recommendations,
    SVDRecommender,
)


# ──────────────────────────────────────────────────────────────────────────────
# Fixtures compartidos
# ──────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def small_R():
    """Matriz 5×4 con algunos ceros (ítems no calificados)."""
    return np.array([
        [5, 3, 0, 1],
        [4, 0, 0, 1],
        [1, 1, 0, 5],
        [1, 0, 0, 4],
        [0, 1, 5, 4],
    ], dtype=np.float64)


@pytest.fixture
def square_R():
    """Matriz cuadrada densa para verificación exacta de SVD."""
    return np.array([
        [4, 3, 0, 2, 1],
        [5, 0, 4, 0, 2],
        [0, 3, 0, 1, 4],
        [1, 2, 3, 0, 5],
        [0, 0, 5, 3, 0],
    ], dtype=np.float64)


@pytest.fixture
def trained_model(small_R):
    """SVDRecommender ya entrenado con la matriz pequeña."""
    user_map = {u: u for u in range(small_R.shape[0])}
    item_map = {i: i for i in range(small_R.shape[1])}
    model = SVDRecommender(k=2)
    model.item_titles = {i: f"Movie {i}" for i in range(small_R.shape[1])}
    model.fit(small_R, user_map, item_map)
    return model


# ──────────────────────────────────────────────────────────────────────────────
# 1. Tests de normalize_ratings
# ──────────────────────────────────────────────────────────────────────────────

class TestNormalizeRatings:

    def test_means_only_from_rated_cells(self, small_R):
        """μ_u se calcula solo sobre celdas ≠ 0."""
        _, means = normalize_ratings(small_R)
        # Usuario 0: [5,3,1] → media = 3.0
        assert means[0] == pytest.approx(3.0)
        # Usuario 1: [4,1] → media = 2.5
        assert means[1] == pytest.approx(2.5)

    def test_zero_cells_remain_zero(self, small_R):
        """Los ceros (no calificados) deben permanecer en 0 tras normalizar."""
        R_norm, _ = normalize_ratings(small_R)
        zero_mask = small_R == 0
        assert np.all(R_norm[zero_mask] == 0.0)

    def test_rated_cells_centered(self, small_R):
        """Las celdas calificadas deben centrase cerca de 0."""
        R_norm, means = normalize_ratings(small_R)
        for u in range(small_R.shape[0]):
            rated = small_R[u, :] != 0
            if rated.sum() > 0:
                centered_mean = R_norm[u, rated].mean()
                assert centered_mean == pytest.approx(0.0, abs=1e-10)

    def test_output_shape_preserved(self, small_R):
        """La normalización no cambia las dimensiones."""
        R_norm, means = normalize_ratings(small_R)
        assert R_norm.shape == small_R.shape
        assert means.shape == (small_R.shape[0],)

    def test_all_zeros_row(self):
        """Usuario sin calificaciones → media 0, fila sin cambios."""
        R = np.array([[5, 3, 0], [0, 0, 0]], dtype=np.float64)
        R_norm, means = normalize_ratings(R)
        assert means[1] == pytest.approx(0.0)
        assert np.all(R_norm[1, :] == 0.0)


# ──────────────────────────────────────────────────────────────────────────────
# 2. Tests de compute_svd_manual
# ──────────────────────────────────────────────────────────────────────────────

class TestComputeSVDManual:

    def test_output_shapes(self, small_R):
        """U, sigma, Vt deben tener shapes correctos."""
        R_norm, _ = normalize_ratings(small_R)
        U, sigma, Vt = compute_svd_manual(R_norm)
        r = sigma.shape[0]
        assert U.shape[0] == small_R.shape[0]   # m filas en U
        assert U.shape[1] == r
        assert Vt.shape == (r, small_R.shape[1]) # r×n

    def test_singular_values_non_negative(self, small_R):
        """Todos los σ_i deben ser ≥ 0 (propiedad fundamental de SVD)."""
        R_norm, _ = normalize_ratings(small_R)
        _, sigma, _ = compute_svd_manual(R_norm)
        assert np.all(sigma >= 0)

    def test_singular_values_descending(self, small_R):
        """Los valores singulares deben estar en orden descendente."""
        R_norm, _ = normalize_ratings(small_R)
        _, sigma, _ = compute_svd_manual(R_norm)
        assert np.all(np.diff(sigma) <= 1e-10), "σ no están en orden descendente"

    def test_reconstruction_approximation(self, square_R):
        """U Σ Vᵀ debe aproximar la matriz original razonablemente."""
        R_norm, means = normalize_ratings(square_R)
        U, sigma, Vt = compute_svd_manual(R_norm)
        R_approx = U @ np.diag(sigma) @ Vt
        # Error de Frobenius debe ser pequeño
        error = np.linalg.norm(R_norm - R_approx, 'fro')
        assert error < 1e-8, f"Error de Frobenius muy alto: {error:.6f}"

    def test_u_columns_orthonormal(self, square_R):
        """Las columnas de U deben ser ortogonales (UᵀU ≈ I)."""
        R_norm, _ = normalize_ratings(square_R)
        U, sigma, _ = compute_svd_manual(R_norm)
        r = sigma.shape[0]
        UtU = U.T @ U
        assert np.allclose(UtU, np.eye(r), atol=1e-8), "U no es ortogonal"

    def test_v_rows_orthonormal(self, square_R):
        """Las filas de Vt deben ser ortogonales (Vt Vtᵀ ≈ I)."""
        R_norm, _ = normalize_ratings(square_R)
        _, sigma, Vt = compute_svd_manual(R_norm)
        r = sigma.shape[0]
        VtVt_T = Vt @ Vt.T
        assert np.allclose(VtVt_T, np.eye(r), atol=1e-8), "V no es ortogonal"

    def test_frobenius_norm_property(self, square_R):
        """||A||_F² ≈ Σ σ_i² (propiedad de la norma de Frobenius)."""
        R_norm, _ = normalize_ratings(square_R)
        _, sigma, _ = compute_svd_manual(R_norm)
        frob_squared  = np.linalg.norm(R_norm, 'fro') ** 2
        sigma_squared = np.sum(sigma ** 2)
        assert frob_squared == pytest.approx(sigma_squared, rel=1e-6)


# ──────────────────────────────────────────────────────────────────────────────
# 3. Tests de truncate_svd
# ──────────────────────────────────────────────────────────────────────────────

class TestTruncateSVD:

    def test_output_shapes_with_k(self, small_R):
        """Los shapes deben reflejar el k seleccionado."""
        R_norm, _ = normalize_ratings(small_R)
        U, sigma, Vt = compute_svd_manual(R_norm)
        k = 2
        U_k, s_k, Vt_k = truncate_svd(U, sigma, Vt, k)
        assert U_k.shape[1] == k
        assert s_k.shape[0] == k
        assert Vt_k.shape[0] == k

    def test_k_larger_than_rank_clips(self, small_R):
        """Si k > rango efectivo, debe truncarse al rango disponible."""
        R_norm, _ = normalize_ratings(small_R)
        U, sigma, Vt = compute_svd_manual(R_norm)
        U_k, s_k, Vt_k = truncate_svd(U, sigma, Vt, k=9999)
        assert s_k.shape[0] == sigma.shape[0]  # no supera el rango real

    def test_variance_explained_increases_with_k(self, square_R):
        """Mayor k → mayor varianza explicada."""
        R_norm, _ = normalize_ratings(square_R)
        U, sigma, Vt = compute_svd_manual(R_norm)
        total = (sigma ** 2).sum()
        explained = [(sigma[:k] ** 2).sum() / total for k in range(1, len(sigma) + 1)]
        assert all(x <= y for x, y in zip(explained, explained[1:])), \
            "La varianza explicada no es monótonamente creciente"

    def test_k1_uses_top_singular_value(self, square_R):
        """Con k=1, se usa solo el σ más grande."""
        R_norm, _ = normalize_ratings(square_R)
        U, sigma, Vt = compute_svd_manual(R_norm)
        _, s_k, _ = truncate_svd(U, sigma, Vt, k=1)
        assert s_k[0] == pytest.approx(sigma[0])


# ──────────────────────────────────────────────────────────────────────────────
# 4. Tests de reconstruct
# ──────────────────────────────────────────────────────────────────────────────

class TestReconstruct:

    def test_output_shape(self, small_R):
        """R̂ debe tener las mismas dimensiones que R."""
        R_norm, means = normalize_ratings(small_R)
        U, sigma, Vt = compute_svd_manual(R_norm)
        U_k, s_k, Vt_k = truncate_svd(U, sigma, Vt, k=2)
        R_hat = reconstruct(U_k, s_k, Vt_k, means)
        assert R_hat.shape == small_R.shape

    def test_predictions_in_rating_range(self, small_R):
        """Todas las predicciones deben estar en [1, 5]."""
        R_norm, means = normalize_ratings(small_R)
        U, sigma, Vt = compute_svd_manual(R_norm)
        U_k, s_k, Vt_k = truncate_svd(U, sigma, Vt, k=3)
        R_hat = reconstruct(U_k, s_k, Vt_k, means, rating_min=1.0, rating_max=5.0)
        assert R_hat.min() >= 1.0 - 1e-9
        assert R_hat.max() <= 5.0 + 1e-9

    def test_denormalization_applied(self, small_R):
        """La desnormalización debe desplazar las predicciones correctamente."""
        R_norm, means = normalize_ratings(small_R)
        U, sigma, Vt = compute_svd_manual(R_norm)
        U_k, s_k, Vt_k = truncate_svd(U, sigma, Vt, k=3)
        R_hat = reconstruct(U_k, s_k, Vt_k, means)
        # El promedio de R̂ debe estar cerca del promedio de las medias de usuarios
        avg_mean = means[means > 0].mean()
        assert abs(R_hat.mean() - avg_mean) < 1.5, \
            "La desnormalización parece no haberse aplicado"

    def test_known_cells_low_error(self, small_R):
        """Error en celdas conocidas debe ser aceptable (k alto)."""
        R_norm, means = normalize_ratings(small_R)
        U, sigma, Vt = compute_svd_manual(R_norm)
        k = min(4, sigma.shape[0])
        U_k, s_k, Vt_k = truncate_svd(U, sigma, Vt, k=k)
        R_hat = reconstruct(U_k, s_k, Vt_k, means)
        mask = small_R != 0
        rmse = float(np.sqrt(((small_R[mask] - R_hat[mask]) ** 2).mean()))
        assert rmse < 1.5, f"RMSE en celdas conocidas muy alto: {rmse:.4f}"


# ──────────────────────────────────────────────────────────────────────────────
# 5. Tests de get_top_n_recommendations
# ──────────────────────────────────────────────────────────────────────────────

class TestGetTopNRecommendations:

    def test_returns_n_items(self, small_R):
        """Debe retornar exactamente n recomendaciones (si hay suficientes ítems)."""
        R_norm, means = normalize_ratings(small_R)
        U, sigma, Vt = compute_svd_manual(R_norm)
        U_k, s_k, Vt_k = truncate_svd(U, sigma, Vt, k=2)
        R_hat = reconstruct(U_k, s_k, Vt_k, means)
        item_map_inv = {i: i for i in range(small_R.shape[1])}
        item_titles  = {i: f"Movie {i}" for i in range(small_R.shape[1])}
        recs = get_top_n_recommendations(R_hat, small_R, 0, item_map_inv, item_titles, n=2)
        assert len(recs) == 2

    def test_excludes_already_rated(self, small_R):
        """No debe recomendar ítems que el usuario ya calificó."""
        R_norm, means = normalize_ratings(small_R)
        U, sigma, Vt = compute_svd_manual(R_norm)
        U_k, s_k, Vt_k = truncate_svd(U, sigma, Vt, k=2)
        R_hat = reconstruct(U_k, s_k, Vt_k, means)
        item_map_inv = {i: i for i in range(small_R.shape[1])}
        item_titles  = {i: f"Movie {i}" for i in range(small_R.shape[1])}
        user_idx = 0
        rated_items = set(np.where(small_R[user_idx, :] != 0)[0].tolist())
        # n_unseen = ítems que el usuario NO ha calificado
        n_unseen = small_R.shape[1] - len(rated_items)
        recs = get_top_n_recommendations(
            R_hat, small_R, user_idx, item_map_inv, item_titles, n=n_unseen
        )
        recommended_items = {r["item_id"] for r in recs}
        assert recommended_items.isdisjoint(rated_items), \
            "Se recomendaron ítems ya calificados"

    def test_sorted_descending(self, small_R):
        """Las recomendaciones deben estar ordenadas por rating predicho desc."""
        R_norm, means = normalize_ratings(small_R)
        U, sigma, Vt = compute_svd_manual(R_norm)
        U_k, s_k, Vt_k = truncate_svd(U, sigma, Vt, k=2)
        R_hat = reconstruct(U_k, s_k, Vt_k, means)
        item_map_inv = {i: i for i in range(small_R.shape[1])}
        item_titles  = {i: f"Movie {i}" for i in range(small_R.shape[1])}
        recs = get_top_n_recommendations(R_hat, small_R, 0, item_map_inv, item_titles, n=10)
        ratings = [r["predicted_rating"] for r in recs]
        assert ratings == sorted(ratings, reverse=True)

    def test_returns_dict_keys(self, small_R):
        """Cada recomendación debe tener las claves correctas."""
        R_norm, means = normalize_ratings(small_R)
        U, sigma, Vt = compute_svd_manual(R_norm)
        U_k, s_k, Vt_k = truncate_svd(U, sigma, Vt, k=2)
        R_hat = reconstruct(U_k, s_k, Vt_k, means)
        item_map_inv = {i: i for i in range(small_R.shape[1])}
        item_titles  = {i: f"Movie {i}" for i in range(small_R.shape[1])}
        recs = get_top_n_recommendations(R_hat, small_R, 0, item_map_inv, item_titles, n=2)
        for r in recs:
            assert "item_id"          in r
            assert "title"            in r
            assert "predicted_rating" in r


# ──────────────────────────────────────────────────────────────────────────────
# 6. Tests de SVDRecommender (clase completa)
# ──────────────────────────────────────────────────────────────────────────────

class TestSVDRecommender:

    def test_fit_sets_attributes(self, trained_model):
        """Después de fit(), los atributos principales deben existir."""
        assert trained_model.R_hat      is not None
        assert trained_model.user_means is not None
        assert trained_model.U          is not None
        assert trained_model.sigma      is not None
        assert trained_model.Vt         is not None

    def test_recommend_returns_list(self, trained_model):
        """recommend() debe retornar una lista."""
        recs = trained_model.recommend(user_id=0, n=2)
        assert isinstance(recs, list)

    def test_recommend_n_results(self, trained_model, small_R):
        """recommend() con n=2 retorna máx 2 ítems."""
        recs = trained_model.recommend(user_id=0, n=2)
        assert len(recs) <= 2

    def test_recommend_unknown_user_raises(self, trained_model):
        """Usuario desconocido debe lanzar KeyError."""
        with pytest.raises(KeyError):
            trained_model.recommend(user_id=9999)

    def test_recommend_no_fit_raises(self, small_R):
        """Llamar recommend() sin fit() debe lanzar RuntimeError."""
        model = SVDRecommender(k=2)
        with pytest.raises(RuntimeError, match="fit"):
            model.recommend(user_id=0)

    def test_predict_in_range(self, trained_model):
        """predict() debe retornar un valor en [1, 5]."""
        pred = trained_model.predict(user_id=0, item_id=2)
        assert 1.0 <= pred <= 5.0

    def test_k_truncation_shape(self, small_R):
        """Las matrices U y Vt deben tener k columnas/filas."""
        user_map = {u: u for u in range(small_R.shape[0])}
        item_map = {i: i for i in range(small_R.shape[1])}
        k = 2
        model = SVDRecommender(k=k)
        model.item_titles = {}
        model.fit(small_R, user_map, item_map)
        assert model.U.shape[1]  == k
        assert model.Vt.shape[0] == k


# ──────────────────────────────────────────────────────────────────────────────
# 7. Tests de métricas (RMSE y MAE)
# ──────────────────────────────────────────────────────────────────────────────

class TestMetrics:

    def test_rmse_perfect_predictions(self):
        """RMSE de predicciones perfectas debe ser 0."""
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        rmse = float(np.sqrt(((y - y) ** 2).mean()))
        assert rmse == pytest.approx(0.0)

    def test_mae_perfect_predictions(self):
        """MAE de predicciones perfectas debe ser 0."""
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        mae = float(np.abs(y - y).mean())
        assert mae == pytest.approx(0.0)

    def test_rmse_penalizes_large_errors(self):
        """RMSE debe ser > MAE cuando hay errores grandes (penalización cuadrática)."""
        y_true = np.array([1.0, 5.0])
        y_pred = np.array([1.0, 1.0])
        rmse = float(np.sqrt(((y_true - y_pred) ** 2).mean()))
        mae  = float(np.abs(y_true - y_pred).mean())
        assert rmse > mae

    def test_rmse_known_value(self):
        """RMSE con error constante de 1 debe ser exactamente 1."""
        y_true = np.array([3.0, 3.0, 3.0, 3.0])
        y_pred = np.array([2.0, 2.0, 2.0, 2.0])
        rmse = float(np.sqrt(((y_true - y_pred) ** 2).mean()))
        assert rmse == pytest.approx(1.0)

    def test_mae_known_value(self):
        """MAE con error constante de 2 debe ser exactamente 2."""
        y_true = np.array([4.0, 4.0, 4.0])
        y_pred = np.array([2.0, 2.0, 2.0])
        mae = float(np.abs(y_true - y_pred).mean())
        assert mae == pytest.approx(2.0)
