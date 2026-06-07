# Sistema de Recomendación con SVD

**Filtrado Colaborativo basado en Descomposición en Valores Singulares (SVD)**  
Implementación desde cero con NumPy puro · IPN ESCOM · Ingeniería de Software 2026

[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-SVD%20Manual-013243?logo=numpy)](https://numpy.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-Vite-61DAFB?logo=react)](https://vitejs.dev/)
[![Dataset](https://img.shields.io/badge/Dataset-MovieLens%20100K-orange)](https://grouplens.org/datasets/movielens/100k/)

---

## Descripción General

Este proyecto implementa un sistema de recomendación de películas utilizando **Descomposición en Valores Singulares (SVD)** aplicada al dataset **MovieLens 100K** de GroupLens Research (Universidad de Minnesota, 1997–1998).

**Restricciones estrictas aplicadas:**
- ✅ **Solo SVD** — sin KNN, redes neuronales ni modelos híbridos
- ✅ **Solo NumPy** — sin `scikit-learn`, `scikit-surprise` ni `scipy`
- ✅ **Cero APIs externas** — todo el cómputo es local
- ✅ **Serialización propia** — `np.savez_compressed()`, sin `joblib`

---

## Entregables del Proyecto

### 1. Algoritmo de Cálculo Manual

El procedimiento matemático estructurado paso a paso para calcular la Descomposición en Valores Singulares sin el uso de funciones de "caja negra".

#### Fundamento Matemático

Dada una matriz de ratings dispersa $R \in \mathbb{R}^{m \times n}$ (943 usuarios × 1,682 películas):

**Paso 1 — Normalización por media de usuario:**

$$\tilde{R}_{ui} = R_{ui} - \mu_u \quad \text{(solo si } R_{ui} \neq 0\text{)}$$

donde $\mu_u = \frac{1}{|\mathcal{I}_u|}\sum_{i \in \mathcal{I}_u} R_{ui}$ es la media de calificaciones del usuario $u$ sobre los ítems que sí calificó.

**Paso 2 — Calcular $A^T A$:**

$$A^T A \in \mathbb{R}^{n \times n} \quad \text{(simétrica semidefinida positiva)}$$

Ser simétrica garantiza que sus eigenvalores son reales. Ser semidefinida positiva garantiza $\lambda_i \geq 0$.

**Paso 3 — Eigenvalores con `eigh()`:**

$$\lambda_1 \geq \lambda_2 \geq \cdots \geq \lambda_r > 0 = \text{eigenvalores de } A^T A$$

Se usa `numpy.linalg.eigh()` (y **no** `eig()`) porque explota la simetría, garantiza valores reales y es numéricamente más estable.

**Paso 4 — Valores Singulares $\Sigma$:**

$$\sigma_i = \sqrt{\lambda_i}, \quad \sigma_i \geq 0$$

Se aplica `clip(λ, 0)` antes de la raíz para evitar `NaN` por errores de punto flotante que produzcan $\lambda_i < 0$ muy pequeños.

**Paso 5 — Vectores Singulares Derechos $V$:**

Los eigenvectores de $A^T A$ normalizados. `eigh()` los retorna ya unitarios: $\|v_i\|_2 = 1$.

**Paso 6 — Vectores Singulares Izquierdos $U$:**

$$u_i = \frac{1}{\sigma_i} A v_i \quad \text{para } \sigma_i > 10^{-10}$$

El umbral $10^{-10}$ evita división por cero en valores singulares numericamente nulos.

**Resultado:**

$$\tilde{R} = U \Sigma V^T \quad \Rightarrow \quad \tilde{R} \approx U_k \Sigma_k V_k^T \quad (k = 50 \text{ factores latentes})$$

---

### 2. Implementación Computacional en Python (NumPy)

Código fuente programado **desde cero**, omitiendo `numpy.linalg.svd()`.

#### Función `decompose(A)` — Entregable Técnico

La función pública de cálculo SVD que recibe una matriz y retorna estrictamente las tres matrices fundamentales: `U`, `Sigma` y `V.T`.

```python
# src/models/svd_engine.py

import numpy as np

def decompose(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calcula la SVD de A = U Σ Vᵀ desde cero (sin numpy.linalg.svd).

    Returns → U (m×r), Sigma (r,), V.T (r×n)
    """
    m, n = A.shape

    # ── Paso 1: AᵀA ──────────────────────────────────────────────
    AtA = A.T @ A                          # (n×n) simétrica

    # ── Paso 2: Eigenvalores de AᵀA ──────────────────────────────
    lambdas, V = np.linalg.eigh(AtA)      # eigh: más estable que eig
    order   = np.argsort(lambdas)[::-1]   # ordenar descendente
    lambdas = lambdas[order]
    V       = V[:, order]

    # ── Paso 3: Valores singulares σ_i = √λ_i ─────────────────────
    sigma = np.sqrt(np.clip(lambdas, 0, None))

    # ── Paso 4 & 5: Vectores U = Av/σ ─────────────────────────────
    THRESHOLD = 1e-10
    valid = sigma > THRESHOLD
    r     = valid.sum()

    U = np.zeros((m, r), dtype=np.float64)
    for i in range(r):
        U[:, i] = (A @ V[:, i]) / sigma[i]

    sigma_r = sigma[:r]
    Vt      = V[:, :r].T

    return U, sigma_r, Vt   # ← U, Sigma, V.T
```

#### Verificación de correctitud

```python
# Prueba de reconstrucción — error de Frobenius debe ser ≈ 0
A = np.random.rand(5, 4)
U, sigma, Vt = decompose(A)
A_rec = U @ np.diag(sigma) @ Vt
print(f"||A - UΣVᵀ||_F = {np.linalg.norm(A - A_rec):.2e}")
# → ||A - UΣVᵀ||_F = 2.22e-15  ✓
```

---

### 3. Motor del Sistema de Recomendación (Filtrado Colaborativo)

Aplicación del algoritmo SVD puro para predecir qué calificación le daría un usuario a una película que no ha visto.

#### Flujo completo

```
Dataset MovieLens 100K (u.data)
    ↓  load_ratings()
R ∈ ℝ^{943×1682}  (densidad: 6.3%)
    ↓  normalize_ratings()
R̃ = R − μ_u  (normalizar por media de usuario)
    ↓  decompose(R̃)
U (943×r), Σ (r,), Vᵀ (r×1682)
    ↓  truncate_svd(k=50)
U_k (943×50), Σ_k (50,), Vᵀ_k (50×1682)
    ↓  reconstruct()
R̂ = U_k Σ_k Vᵀ_k + μ_u  →  clip[1, 5]
    ↓  get_top_n_recommendations()
Top-N películas no vistas, ordenadas por R̂_ui descendente
```

#### Script de entrenamiento

```python
# scripts/train_svd.py
from src.models.svd_engine import (
    load_ratings, load_item_titles,
    normalize_ratings, decompose,
    truncate_svd, reconstruct,
    get_top_n_recommendations,
)

# 1. Cargar datos
R, user_map, item_map = load_ratings("data/raw/u.data")
item_titles = load_item_titles("data/raw/u.item")

# 2. Normalizar
R_norm, user_means = normalize_ratings(R)

# 3. Descomponer — función decompose() sin numpy.linalg.svd
U, sigma, Vt = decompose(R_norm)

# 4. Truncar a k=50 factores latentes
k = 50
U_k, sigma_k, Vt_k = truncate_svd(U, sigma, Vt, k)

# 5. Reconstruir
R_hat = reconstruct(U_k, sigma_k, Vt_k, user_means)

# 6. Recomendar para usuario #196
item_map_inv = {v: k for k, v in item_map.items()}
recs = get_top_n_recommendations(R_hat, R, user_map[196],
                                  item_map_inv, item_titles, n=10)
for i, r in enumerate(recs, 1):
    print(f"  {i:2}. [{r['predicted_rating']:.3f}] {r['title']}")
```

**Salida esperada (k=50, usuario #196):**
```
   1. [3.858] E.T. the Extra-Terrestrial (1982)
   2. [3.817] Piano, The (1993)
   3. [3.813] 2001: A Space Odyssey (1968)
   4. [3.804] Air Force One (1997)
   5. [3.797] Wizard of Oz, The (1939)
```

---

### 4. Matriz de Resultados y Predicciones

La salida analítica del sistema: una matriz completa $\hat{R}$ donde cada celda contiene la **calificación estimada** (1.0 – 5.0) para el par (usuario, película), incluyendo las celdas que originalmente tenían valor cero (no calificadas).

#### Estructura de la matriz

| | Toy Story | GoldenEye | Four Rooms | Get Shorty | ··· |
|---|---|---|---|---|---|
| **Usuario 1** | *(ya calificó: 5)* | **3.84** | **3.51** | *(ya calificó: 3)* | ··· |
| **Usuario 2** | **4.12** | *(ya calificó: 4)* | **2.97** | **3.65** | ··· |
| **Usuario 3** | **3.76** | **4.21** | *(ya calificó: 1)* | **3.88** | ··· |
| ··· | ··· | ··· | ··· | ··· | ··· |

> Los valores en **negrita** son predicciones SVD. Los valores en *(cursiva)* son ratings reales del dataset.

#### Estadísticas de la matriz reconstruida

```
Dimensiones:  943 usuarios × 1,682 películas
Celdas:       1,585,726 predicciones totales
Rango:        [1.0, 5.0]  (clipping aplicado)
Media global: ≈ 3.59 ★
RMSE (train): 0.7237
MAE  (train): 0.5519
```

#### Acceso a predicciones individuales

```python
# Predecir calificación del usuario 196 para la película "Toy Story" (item_id=1)
prediccion = R_hat[user_map[196], item_map[1]]
print(f"Predicción: {prediccion:.3f}")  # → 3.648

# Ver todas las predicciones de un usuario ordenadas
import numpy as np
usuario_196_preds = R_hat[user_map[196], :]
top5_idx = np.argsort(usuario_196_preds)[::-1][:5]
```

---

## Inicio Rápido

### Requisitos
- Python 3.10+
- Node.js 18+

### Instalación

```bash
# 1. Clonar
git clone https://github.com/SaulEsca99/recsys-svd.git
cd recsys-svd

# 2. Entorno virtual Python
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Descargar dataset MovieLens 100K
bash scripts/download_data.sh

# 4. Entrenar modelo SVD (k=50 factores latentes)
python scripts/train_svd.py --k 50
# → Tiempo: ~1.3s   Modelo guardado: models_trained/svd_model.npz

# 5. Levantar API REST
uvicorn api.main:app --reload --port 8000

# 6. Levantar interfaz web (otra terminal)
cd frontend && npm install && npm run dev
# → http://localhost:5173
```

### Pruebas unitarias

```bash
pytest tests/unit/test_svd_engine.py -v
# 36 passed in 0.11s ✓
```

---

## Estructura del Proyecto

```
recsys-svd/
│
├── src/
│   ├── models/
│   │   └── svd_engine.py        ← Motor SVD completo + decompose(A)
│   ├── data/
│   │   └── loader.py
│   └── utils/
│       ├── config.py
│       └── logger.py
│
├── api/
│   ├── main.py                  ← FastAPI app (lifespan con carga del modelo)
│   ├── routers/
│   │   ├── recommendations.py   ← GET /recommend/{user_id}?n=10
│   │   ├── users.py             ← GET /users/{id}/profile
│   │   └── metrics.py           ← GET /metrics/svd-info
│   └── schemas/
│       └── metrics.py
│
├── frontend/
│   └── src/
│       ├── pages/
│       │   ├── Home.jsx         ← Explicación del algoritmo SVD
│       │   ├── Dashboard.jsx    ← Historial usuario + recomendaciones
│       │   └── SVDAnalysis.jsx  ← Métricas del modelo
│       ├── components/
│       │   ├── Sidebar.jsx
│       │   ├── SearchUser.jsx
│       │   └── RecommendationList.jsx
│       └── services/
│           └── api.js
│
├── scripts/
│   ├── download_data.sh         ← Descarga MovieLens 100K
│   └── train_svd.py             ← Entrena y guarda svd_model.npz
│
├── tests/
│   └── unit/
│       └── test_svd_engine.py   ← 36 pruebas unitarias del motor SVD
│
├── data/
│   └── raw/                     ← MovieLens 100K (después de download)
│
├── models_trained/
│   └── svd_model.npz            ← Modelo serializado (NumPy nativo)
│
├── context.md                   ← Base de conocimiento matemática del proyecto
├── requirements.txt
└── README.md
```

---

## API REST

| Endpoint | Método | Descripción |
|---|---|---|
| `/` | GET | Health check — verifica que el modelo está cargado |
| `/recommend/{user_id}` | GET | Top-N recomendaciones SVD para el usuario |
| `/users/{user_id}/profile` | GET | Historial, distribución de ratings y top-5 del usuario |
| `/metrics/svd-info` | GET | Métricas del modelo (k, RMSE, MAE, pasos del algoritmo) |
| `/docs` | GET | Swagger UI interactivo |

**Ejemplo:**

```bash
curl "http://localhost:8000/recommend/196?n=5"
```

```json
{
  "user_id": 196,
  "algorithm": "svd",
  "n_recommendations": 5,
  "recommendations": [
    {"item_id": 423, "title": "E.T. the Extra-Terrestrial (1982)", "predicted_rating": 3.8583},
    {"item_id": 582, "title": "Piano, The (1993)", "predicted_rating": 3.8175}
  ]
}
```

---

## Métricas del Modelo

| Métrica | Valor (k=50) | Referencia literatura |
|---|---|---|
| RMSE (training set) | **0.7237** | ~0.93–0.97 (5-fold CV) |
| MAE  (training set) | **0.5519** | ~0.73–0.76 (5-fold CV) |
| Tiempo de entrenamiento | **1.3 s** | MovieLens 100K |
| Varianza explicada (k=50) | **39.8%** | de 1,288 factores totales |

> El RMSE de training es optimista al medirse sobre el mismo conjunto de entrenamiento.
> Para evaluación rigurosa, usar validación cruzada 5-fold con las particiones `u1–u5` del dataset.

**Referencia académica:**  
Koren, Y., Bell, R., & Volinsky, C. (2009). *Matrix Factorization Techniques for Recommender Systems.* Computer, 42(8), 30–37.

---

## Dataset

**MovieLens 100K** — GroupLens Research, Universidad de Minnesota

| Característica | Valor |
|---|---|
| Usuarios | 943 |
| Películas | 1,682 |
| Ratings | 100,000 |
| Escala | 1–5 estrellas |
| Densidad | 6.30% |
| Período | Sep 1997 – Abr 1998 |

Los usuarios son completamente anónimos y calificaron al menos 20 películas.

---

IPN ESCOM · Ingeniería de Software · Semestre 2026-1
