"""
svd_engine.py
=============
Motor SVD para filtrado colaborativo — implementado desde cero con NumPy.

Arquitectura matemática (context.md §3 y §4):
──────────────────────────────────────────────
1. Preprocesamiento: R̃_ui = R_ui − μ_u   (normalización por media de usuario)
2. SVD manual:
      a) Calcular AᵀA  (simétrica y semidefinida positiva)
      b) Eigenvalores con numpy.linalg.eigh()  → λ_i ordenados desc
      c) Valores singulares: σ_i = sqrt(λ_i)  (con clip para evitar NaN)
      d) Vectores derechos V: eigenvectores de AᵀA, normalizados
      e) Vectores izquierdos U: u_i = (1/σ_i) · A · v_i  (σ_i > 1e-10)
3. Truncación a k factores latentes (reducción dimensional)
4. Reconstrucción: R̂ = U_k · Σ_k · Vᵀ_k  (aproximación de rango k)
5. Desnormalización: r̂_ui = R̂_ui + μ_u

Restricciones respetadas:
  ✅ Solo SVD
  ✅ Solo NumPy (sin Surprise, sklearn, scipy)
  ✅ Cero llamadas a APIs externas
"""

import numpy as np
from pathlib import Path


# ──────────────────────────────────────────────────────────────────────────────
# 1. CARGA DE DATOS
# ──────────────────────────────────────────────────────────────────────────────

def load_ratings(filepath: str) -> tuple[np.ndarray, dict, dict]:
    """
    Carga el archivo u.data de MovieLens 100K y construye la matriz R.

    Formato del archivo: user_id  item_id  rating  timestamp  (tab-separado)

    Returns
    -------
    R : np.ndarray, shape (n_users, n_items)
        Matriz de calificaciones. Cero = no calificado.
    user_map : dict  {user_id_original → índice_fila}
    item_map : dict  {item_id_original → índice_columna}
    """
    data = np.loadtxt(filepath, dtype=int, usecols=(0, 1, 2))

    user_ids = np.unique(data[:, 0])
    item_ids = np.unique(data[:, 1])

    user_map = {uid: i for i, uid in enumerate(user_ids)}
    item_map = {iid: i for i, iid in enumerate(item_ids)}

    n_users = len(user_ids)
    n_items = len(item_ids)
    R = np.zeros((n_users, n_items), dtype=np.float64)

    for row in data:
        u, i, r = int(row[0]), int(row[1]), float(row[2])
        R[user_map[u], item_map[i]] = r

    print(f"[Loader] Matriz cargada: {n_users} usuarios × {n_items} ítems")
    print(f"[Loader] Ratings cargados: {len(data):,}")
    density = len(data) / (n_users * n_items) * 100
    print(f"[Loader] Densidad: {density:.2f}%")

    return R, user_map, item_map


def load_item_titles(filepath: str) -> dict:
    """
    Carga u.item y retorna {item_id_original → título}.
    El archivo está en latin-1 y separado por '|'.
    """
    titles = {}
    with open(filepath, encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("|")
            if len(parts) >= 2:
                titles[int(parts[0])] = parts[1]
    return titles


# ──────────────────────────────────────────────────────────────────────────────
# 2. PREPROCESAMIENTO — Normalización por media de usuario
# ──────────────────────────────────────────────────────────────────────────────

def normalize_ratings(R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Centra la matriz restando la media de cada usuario.

    Para cada usuario u:
        μ_u = mean(R_u,i)  solo para i donde R_u,i ≠ 0
        R̃_u,i = R_u,i − μ_u  si R_u,i ≠ 0  (los ceros permanecen en 0)

    Parameters
    ----------
    R : np.ndarray (m, n)   Matriz original con ceros = no calificado

    Returns
    -------
    R_norm : np.ndarray (m, n)  Matriz normalizada
    user_means : np.ndarray (m,)  Media de cada usuario
    """
    user_means = np.zeros(R.shape[0], dtype=np.float64)
    R_norm = R.copy()

    for u in range(R.shape[0]):
        rated_mask = R[u, :] != 0          # ítems calificados por u
        if rated_mask.sum() > 0:
            mu_u = R[u, rated_mask].mean()
            user_means[u] = mu_u
            R_norm[u, rated_mask] -= mu_u   # centrar solo las celdas calificadas

    print(f"[Preprocessing] Media global de usuarios: {user_means[user_means>0].mean():.4f}")
    return R_norm, user_means


# ──────────────────────────────────────────────────────────────────────────────
# 3. SVD DESDE CERO — Algoritmo manual con NumPy
# ──────────────────────────────────────────────────────────────────────────────

def compute_svd_manual(
    A: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calcula la SVD completa de A = U Σ Vᵀ desde cero.

    Algoritmo (context.md §3):
    ──────────────────────────
    Paso 1: Calcular AᵀA  (simétrica semidefinida positiva)
    Paso 2: Eigenvalores λ_i = eigh(AᵀA)  — eigh() garantiza valores reales
    Paso 3: σ_i = sqrt(clip(λ_i, 0))  — clip evita NaN por errores de punto flotante
    Paso 4: V = eigenvectores de AᵀA  (columnas = v_i normalizados)
    Paso 5: U: u_i = (1/σ_i) · A · v_i  para σ_i > 1e-10

    Parameters
    ----------
    A : np.ndarray (m, n)

    Returns
    -------
    U     : np.ndarray (m, r)   Vectores singulares izquierdos
    sigma : np.ndarray (r,)     Valores singulares ordenados desc
    Vt    : np.ndarray (r, n)   Vectores singulares derechos transpuestos
    donde r = rango efectivo de A
    """
    m, n = A.shape

    # ── Paso 1: AᵀA ──────────────────────────────────────────────────────────
    # AᵀA es simétrica y semidefinida positiva → eigenvalores reales ≥ 0
    AtA = A.T @ A          # shape: (n, n)

    # ── Paso 2: Eigenvalores y eigenvectores de AᵀA ──────────────────────────
    # eigh() es más estable que eig() para matrices simétricas
    # Retorna eigenvalores en orden ASCENDENTE → invertimos
    lambdas, V = np.linalg.eigh(AtA)   # lambdas: (n,), V: (n, n)

    # Ordenar de mayor a menor
    order   = np.argsort(lambdas)[::-1]
    lambdas = lambdas[order]
    V       = V[:, order]              # columnas = eigenvectores de AᵀA

    # ── Paso 3: Valores singulares σ_i = sqrt(λ_i) ───────────────────────────
    # clip(lambdas, 0) previene NaN cuando errores de punto flotante dan λ < 0
    sigma = np.sqrt(np.clip(lambdas, 0, None))   # shape: (n,)

    # ── Paso 4: Vectores singulares derechos V ────────────────────────────────
    # Ya están normalizados (eigh() retorna eigenvectores unitarios)
    # V[:, i] = v_i  →  Vᵀ[i, :] = v_iᵀ

    # ── Paso 5: Vectores singulares izquierdos U ──────────────────────────────
    # u_i = (1/σ_i) · A · v_i   (solo para σ_i > umbral numérico)
    THRESHOLD = 1e-10
    valid     = sigma > THRESHOLD
    r         = valid.sum()    # rango efectivo

    U = np.zeros((m, r), dtype=np.float64)
    for idx, (i, is_valid) in enumerate(zip(range(n), valid)):
        if not is_valid:
            break
        U[:, idx] = (A @ V[:, i]) / sigma[i]

    sigma_r = sigma[:r]        # valores singulares positivos
    Vt      = V[:, :r].T      # (r, n)

    print(f"[SVD] Rango efectivo: {r} | σ_max={sigma_r[0]:.4f} | σ_min={sigma_r[-1]:.6f}")
    return U, sigma_r, Vt


def decompose(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Función principal de cálculo SVD manual.  ← Entregable Técnico §2

    Recibe una matriz A y calcula las operaciones algebraicas para retornar
    estrictamente las tres matrices fundamentales: U, Sigma y V.T

    Implementación "desde cero" (sin numpy.linalg.svd) para evidenciar
    el proceso matemático completo:
        1. Calcular AᵀA  (simétrica semidefinida positiva)
        2. Eigenvalores λ_i = eigh(AᵀA)  → ordenados descendente
        3. Valores singulares: σ_i = √λ_i  (con clip para evitar NaN)
        4. Vectores derechos V: eigenvectores de AᵀA normalizados
        5. Vectores izquierdos U: u_i = (1/σ_i) · A · v_i

    Parameters
    ----------
    A : np.ndarray  — Matriz de entrada (e.g. R̃, la matriz de ratings normalizada)

    Returns
    -------
    U     : np.ndarray (m, r)   Vectores singulares izquierdos (perfiles de usuarios)
    Sigma : np.ndarray (r,)     Valores singulares ordenados desc (importancia de factores)
    V.T   : np.ndarray (r, n)   Transpuesta de vectores singulares derechos (perfiles de ítems)
    """
    return compute_svd_manual(A)


# ──────────────────────────────────────────────────────────────────────────────
# 4. SVD TRUNCADA — Reducción a k factores latentes
# ──────────────────────────────────────────────────────────────────────────────

def truncate_svd(
    U: np.ndarray,
    sigma: np.ndarray,
    Vt: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Conserva solo los k factores latentes más importantes (SVD truncada).

    La fracción de varianza explicada por k factores:
        explained = sum(σ²[:k]) / sum(σ²)

    Parameters
    ----------
    k : int   Número de factores latentes (dimensión del espacio latente)
    """
    k = min(k, sigma.shape[0])

    explained = (sigma[:k] ** 2).sum() / (sigma ** 2).sum() * 100
    print(f"[SVD-k] k={k} factores | Varianza explicada: {explained:.2f}%")

    return U[:, :k], sigma[:k], Vt[:k, :]


# ──────────────────────────────────────────────────────────────────────────────
# 5. RECONSTRUCCIÓN Y DESNORMALIZACIÓN
# ──────────────────────────────────────────────────────────────────────────────

def reconstruct(
    U_k: np.ndarray,
    sigma_k: np.ndarray,
    Vt_k: np.ndarray,
    user_means: np.ndarray,
    rating_min: float = 1.0,
    rating_max: float = 5.0,
) -> np.ndarray:
    """
    Reconstruye la matriz de predicciones y restaura la escala original.

    R̂ = U_k · Σ_k · Vᵀ_k + μ_u  (broadcast por filas)

    Parameters
    ----------
    rating_min, rating_max : límites para clipping de predicciones

    Returns
    -------
    R_hat : np.ndarray (m, n)   Matriz completa con predicciones en [1, 5]
    """
    # Reconstrucción de la matriz aproximada
    # U_k @ diag(sigma_k) @ Vt_k
    Sigma_k = np.diag(sigma_k)           # (k, k)
    R_hat   = U_k @ Sigma_k @ Vt_k      # (m, n)

    # Desnormalización: sumar media de cada usuario (broadcast vertical)
    R_hat += user_means[:, np.newaxis]

    # Clipping para mantener escala [1, 5]
    R_hat = np.clip(R_hat, rating_min, rating_max)

    print(f"[Reconstruct] R̂ shape: {R_hat.shape}")
    print(f"[Reconstruct] Predicciones — min:{R_hat.min():.3f} | max:{R_hat.max():.3f} | mean:{R_hat.mean():.3f}")
    return R_hat


# ──────────────────────────────────────────────────────────────────────────────
# 6. RECOMENDACIONES — Top-N para un usuario
# ──────────────────────────────────────────────────────────────────────────────

def get_top_n_recommendations(
    R_hat: np.ndarray,
    R_original: np.ndarray,
    user_idx: int,
    item_map_inv: dict,
    item_titles: dict,
    n: int = 10,
) -> list[dict]:
    """
    Genera las top-N recomendaciones para un usuario.

    Excluye ítems que el usuario ya calificó (R_original[user_idx, i] != 0).

    Parameters
    ----------
    R_hat        : Matriz completa de predicciones
    R_original   : Matriz original (para excluir ya vistos)
    user_idx     : Índice interno del usuario
    item_map_inv : {índice_columna → item_id_original}
    item_titles  : {item_id_original → título}
    n            : Número de recomendaciones

    Returns
    -------
    Lista de dicts: [{"item_id", "title", "predicted_rating"}, ...]
    """
    pred_row   = R_hat[user_idx, :].copy()
    seen_mask  = R_original[user_idx, :] != 0

    # Penalizar ítems ya calificados (no recomendar lo ya visto)
    pred_row[seen_mask] = -np.inf

    # Índices de los top-N
    top_indices = np.argsort(pred_row)[::-1][:n]

    recommendations = []
    for col_idx in top_indices:
        item_id = item_map_inv[col_idx]
        title   = item_titles.get(item_id, f"Ítem #{item_id}")
        rating  = float(pred_row[col_idx])
        recommendations.append({
            "item_id":          item_id,
            "title":            title,
            "predicted_rating": round(rating, 4),
        })

    return recommendations


# ──────────────────────────────────────────────────────────────────────────────
# 7. PIPELINE COMPLETO
# ──────────────────────────────────────────────────────────────────────────────

class SVDRecommender:
    """
    Sistema de Recomendación completo basado en SVD puro con NumPy.

    Flujo:
        fit(R)  →  normalize → SVD manual → truncar a k factores → reconstruir
        recommend(user_id, n)  →  top-N sin ítems ya vistos

    Atributos públicos post-fit:
        U, sigma, Vt    : Factores SVD truncados
        R_hat           : Matriz de predicciones completa (m×n)
        user_means      : Media de calificaciones por usuario
    """

    def __init__(self, k: int = 50):
        """
        Parameters
        ----------
        k : int   Número de factores latentes (default: 50)
                  Más k → más precisión pero más cómputo.
                  Recomendado: 20–100 para MovieLens 100K.
        """
        self.k           = k
        self.R_hat       = None
        self.R_original  = None
        self.user_means  = None
        self.U           = None
        self.sigma       = None
        self.Vt          = None
        self.user_map    = {}    # {user_id_original → índice}
        self.item_map    = {}    # {item_id_original → índice}
        self._user_map_inv = {}  # {índice → user_id_original}
        self._item_map_inv = {}  # {índice → item_id_original}
        self.item_titles   = {}

    def fit(self, R: np.ndarray, user_map: dict, item_map: dict) -> "SVDRecommender":
        """
        Entrena el modelo completo.

        Parameters
        ----------
        R        : Matriz de ratings (m×n), ceros = no calificado
        user_map : {user_id_original → índice_fila}
        item_map : {item_id_original → índice_columna}
        """
        print("\n" + "="*60)
        print("  SVD RECOMMENDER — ENTRENAMIENTO")
        print("="*60)

        self.user_map = user_map
        self.item_map = item_map
        self._user_map_inv = {v: k for k, v in user_map.items()}
        self._item_map_inv = {v: k for k, v in item_map.items()}
        self.R_original = R.copy()

        # Paso 1: Normalizar
        print("\n[1/4] Normalizando ratings por media de usuario...")
        R_norm, self.user_means = normalize_ratings(R)

        # Paso 2: SVD manual
        print("\n[2/4] Calculando SVD desde cero (AᵀA → eigh)...")
        U_full, sigma_full, Vt_full = compute_svd_manual(R_norm)

        # Paso 3: Truncar a k factores
        print(f"\n[3/4] Truncando a k={self.k} factores latentes...")
        self.U, self.sigma, self.Vt = truncate_svd(U_full, sigma_full, Vt_full, self.k)

        # Paso 4: Reconstruir
        print("\n[4/4] Reconstruyendo matriz de predicciones...")
        self.R_hat = reconstruct(self.U, self.sigma, self.Vt, self.user_means)

        print("\n✅ Entrenamiento completo.\n")
        return self

    def recommend(
        self,
        user_id: int,
        n: int = 10,
    ) -> list[dict]:
        """
        Genera top-N recomendaciones para un usuario (por su ID original).

        Parameters
        ----------
        user_id : ID original del usuario (ej: 196 en MovieLens)
        n       : Número de recomendaciones

        Returns
        -------
        Lista de dicts con item_id, title, predicted_rating
        """
        if self.R_hat is None:
            raise RuntimeError("Llama a .fit() primero.")

        if user_id not in self.user_map:
            raise KeyError(f"Usuario {user_id} no encontrado en el dataset.")

        user_idx = self.user_map[user_id]

        return get_top_n_recommendations(
            R_hat        = self.R_hat,
            R_original   = self.R_original,
            user_idx     = user_idx,
            item_map_inv = self._item_map_inv,
            item_titles  = self.item_titles,
            n            = n,
        )

    def predict(self, user_id: int, item_id: int) -> float:
        """Predice r̂_ui para un par (usuario, ítem) específico."""
        if self.R_hat is None:
            raise RuntimeError("Llama a .fit() primero.")
        u = self.user_map[user_id]
        i = self.item_map[item_id]
        return float(self.R_hat[u, i])
