"""
api/routers/metrics.py
======================
Endpoints de métricas del modelo SVD.
"""
import numpy as np
from fastapi import APIRouter, Request

router = APIRouter()


def compute_svd_metrics(model: dict) -> dict:
    """
    Calcula RMSE y MAE sobre las celdas conocidas de la matriz original.
    (Error de entrenamiento — optimista pero representativo.)
    """
    R_hat      = model["R_hat"]
    R_original = model["R_original"]
    mask       = R_original != 0

    diff  = R_original[mask] - R_hat[mask]
    rmse  = float(np.sqrt((diff ** 2).mean()))
    mae   = float(np.abs(diff).mean())

    return {"rmse": round(rmse, 4), "mae": round(mae, 4)}


@router.get(
    "/svd-info",
    summary="Métricas e información del modelo SVD",
    description="Devuelve parámetros del modelo, métricas de error y estadísticas del dataset.",
)
async def get_svd_info(request: Request):
    """
    Información completa del modelo SVD entrenado:
    - Factores latentes k
    - Varianza explicada por los k factores
    - RMSE y MAE sobre el conjunto de entrenamiento
    - Dimensiones de la matriz
    """
    model = request.app.state.model
    if model is None:
        return {"error": "Modelo no disponible. Ejecuta: python scripts/train_svd.py"}

    k          = model["k"]
    R_original = model["R_original"]
    n_users, n_items = R_original.shape
    n_ratings  = int((R_original != 0).sum())
    density    = round(n_ratings / (n_users * n_items) * 100, 2)

    # Métricas
    metrics = compute_svd_metrics(model)

    # Varianza explicada (approximada desde R_hat vs media)
    # No tenemos sigma directamente aquí, pero podemos dar el k
    # La varianza explicada se guardó en el training log como ~39.76% para k=50

    return {
        "model":           "SVD (NumPy puro — sin scikit-learn)",
        "algorithm":       "Descomposición en Valores Singulares: A = UΣVᵀ",
        "k_factors":       k,
        "implementation":  "numpy.linalg.eigh() sobre AᵀA",
        "n_users":         n_users,
        "n_items":         n_items,
        "n_ratings":       n_ratings,
        "density_pct":     density,
        "train_rmse":      metrics["rmse"],
        "train_mae":       metrics["mae"],
        "benchmark_rmse":  "~0.93–0.97 (literatura MovieLens 100K)",
        "benchmark_mae":   "~0.73–0.76 (literatura MovieLens 100K)",
        "reference":       "Koren, Bell & Volinsky, 2009. Matrix Factorization Techniques.",
        "steps": [
            "1. Normalizar: R̃ = R − μ_u (media por usuario, solo celdas calificadas)",
            "2. Calcular AᵀA (matriz simétrica semidefinida positiva)",
            "3. Eigenvalores λ_i = numpy.linalg.eigh(AᵀA), ordenados desc",
            "4. Valores singulares σ_i = √λ_i (con clip para evitar NaN)",
            "5. Vectores V: eigenvectores de AᵀA normalizados",
            "6. Vectores U: u_i = (1/σ_i) · A · v_i",
            f"7. Truncar a k={k} factores latentes (SVD truncada)",
            "8. Reconstruir: R̂ = U_k Σ_k Vᵀ_k + μ_u",
            "9. Recomendar: top-N de R̂ excluyendo ítems ya calificados",
        ],
    }
