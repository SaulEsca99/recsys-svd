# Documentación Maestra: Descomposición en Valores Singulares (SVD) y Sistemas de Recomendación

## 1. Introducción y Justificación
La Descomposición en Valores Singulares (SVD) es una de las herramientas más poderosas y versátiles del álgebra lineal para el análisis y manipulación de matrices. A diferencia de técnicas como la descomposición LU (que requiere matrices cuadradas invertibles) o la espectral (que exige matrices cuadradas diagonalizables), la SVD puede aplicarse a cualquier matriz real o compleja, ya sea cuadrada o rectangular, sin importar su rango. 

## 2. Definición Formal
Para cualquier matriz real $A$ de dimensiones $m \times n$ con rango $r \le \min(m, n)$, la SVD expresa $A$ como el producto de tres matrices:

$$A = U \Sigma V^{T}$$

Esta ecuación puede expandirse en una suma de matrices de rango 1, ponderadas por su valor singular, revelando capas de información ordenadas por importancia:

$$A = \sigma_{1} u_{1} v_{1}^{T} + \sigma_{2} u_{2} v_{2}^{T} + \dots + \sigma_{r} u_{r} v_{r}^{T}$$

### Componentes de la SVD
* **$U$ (Vectores singulares izquierdos):** Matriz ortogonal de $m \times m$ ($U^{T}U = I$). Sus columnas $u_{i}$ son los eigenvectores de $AA^{T}$.
* **$\Sigma$ (Valores singulares):** Matriz diagonal de $m \times n$ con los valores singulares $\sigma_{i}$ en la diagonal principal. Se ordenan de mayor a menor: $\sigma_{1} \ge \sigma_{2} \ge \dots \ge \sigma_{r} \ge 0$.
* **$V^{T}$ (Vectores singulares derechos):** Matriz ortogonal de $n \times n$ ($V^{T}V = I$). Las columnas de $V$ (filas de $V^{T}$) son los eigenvectores de $A^{T}A$.

### Propiedades de los Valores Singulares ($\sigma_{i}$)
1. Se calculan como $\sigma_{i} = \sqrt{\lambda_{i}(A^{T}A)} = \sqrt{\lambda_{i}(AA^{T})}$.
2. Son siempre reales y no negativos ($\sigma_{i} \ge 0$).
3. El número de valores distintos de cero equivale al rango $r$ de la matriz $A$.
4. La suma de sus cuadrados es igual a la norma de Frobenius al cuadrado de $A$: $\sum \sigma_{i}^{2} = \|A\|_{F}^{2}$.

## 3. Interpretación Geométrica
Cualquier transformación lineal $A$ se compone invariablemente de tres operaciones elementales:
1. **Rotación por $V^{T}$:** Alinea el vector de entrada con los ejes principales (base ortonormal del espacio de entrada).
2. **Escalado por $\Sigma$:** Estira o comprime cada componente a lo largo del eje según su respectivo $\sigma_{i}$.
3. **Rotación por $U$:** Coloca el vector resultante en su orientación final dentro del espacio de salida.

## 4. Algoritmo Matemático de Cálculo
Para calcular la SVD de forma manual o paso a paso computacionalmente:
1. **Calcular $A^{T}A$:** Genera una matriz simétrica y semidefinida positiva de $n \times n$.
2. **Eigenvalores:** Resolver la ecuación característica $\det(A^{T}A - \lambda I) = 0$ para encontrar $\lambda_{1} \ge \lambda_{2} \ge \dots \ge \lambda_{n} \ge 0$.
3. **Valores Singulares ($\Sigma$):** Calcular $\sigma_{i} = \sqrt{\lambda_{i}}$ y construir la matriz diagonal.
4. **Vectores Singulares Derechos ($V$):** Para cada $\lambda_{i}$, resolver $(A^{T}A - \lambda_{i} I)v_{i} = 0$. Normalizar los vectores resultantes para que tengan longitud unitaria ($v_{i} / \|v_{i}\|$).
5. **Vectores Singulares Izquierdos ($U$):** Calcular usando la relación $u_{i} = (1/\sigma_{i}) \cdot A \cdot v_{i}$.
6. **Verificación:** Comprobar que $A \approx U \Sigma V^{T}$.

## 5. Implementación Base en Python (NumPy)
Implementación algorítmica desde cero, sin cajas negras:

```python
import numpy

def decompose(A: numpy.ndarray):
    # Paso 1: Calcular A^T A
    ATA = numpy.dot(A.T, A)
    
    # Paso 2: Eigenvalores y eigenvectores de A^T A (usando eigh por ser simétrica)
    lambda_i, V = numpy.linalg.eigh(ATA)
    
    # Ordenar de mayor a menor
    index = numpy.argsort(lambda_i)[::-1]
    lambda_i = lambda_i[index]
    V = V[:, index]
    
    # Paso 3: Valores singulares y matriz Sigma (clip para evitar NaN por errores numéricos)
    singular_values = numpy.sqrt(numpy.clip(lambda_i, a_min=0, a_max=None))
    Sigma = numpy.diag(singular_values)
    
    # Paso 5: Calcular U mediante u_i = (1/sigma_i) * A * v_i
    m, n = A.shape
    U = numpy.zeros((m, n))
    for i in range(n):
        if singular_values[i] > 1e-10:   # Evitar divisiones por cero
            U[:, i] = (1.0 / singular_values[i]) * numpy.dot(A, V[:, i])
            
    # Paso 6: Retornar U, Sigma, V^T
    return U, Sigma, V.T
```

---

## 6. Aplicación en Sistemas de Recomendación (Filtrado Colaborativo)

El problema central es una **matriz de calificaciones dispersa** $R$ de dimensiones $m \times n$ (filas = usuarios, columnas = ítems). La mayoría de sus entradas son cero porque los usuarios solo califican una fracción pequeña del catálogo.

La SVD captura **factores latentes** no observables directamente:
- Las filas de $U$ representan el perfil latente de cada **usuario**.
- Las columnas de $V^T$ representan el perfil latente de cada **ítem**.
- Los valores singulares $\sigma_i$ ponderan la importancia de cada dimensión latente.

### Flujo completo del sistema:

**Paso 1 — Preprocesamiento (normalización por media de usuario):**

Para eliminar el sesgo de escala individual (usuarios "generosos" vs "estrictos"), se centra la matriz restando la media de cada usuario. La media $\mu_u$ se calcula *solo* sobre las celdas calificadas (distintas de cero):

$$\tilde{R}_{ui} = R_{ui} - \mu_u \quad \text{(solo si } R_{ui} \neq 0 \text{)}$$

**Paso 2 — SVD truncada (k factores latentes):**

Se aplica SVD sobre $\tilde{R}$ y se retienen solo los $k$ factores más importantes, reduciendo ruido y costo computacional:

$$\tilde{R} \approx U_k \Sigma_k V_k^T$$

La varianza explicada por $k$ factores se mide como:

$$\text{varianza explicada} = \frac{\sum_{i=1}^{k} \sigma_i^2}{\sum_{i=1}^{r} \sigma_i^2} \times 100\%$$

**Paso 3 — Reconstrucción y desnormalización:**

Se reconstruye la matriz aproximada y se restaura la escala original sumando la media de cada usuario:

$$\hat{R} = U_k \Sigma_k V_k^T + \mu_u \quad \text{(broadcast por filas)}$$

**Paso 4 — Generación de recomendaciones:**

Para el usuario $u$, se toman los ítems con mayor $\hat{r}_{ui}$ **excluyendo** los que ya calificó ($R_{ui} \neq 0$).

---

## 7. Reglas de Implementación del Proyecto (NumPy)

Restricciones estrictas aplicadas en `src/models/svd_engine.py`:

| Regla | Implementación |
|---|---|
| Solo SVD | No se usan KNN, redes neuronales ni modelos híbridos |
| Solo NumPy | No se usa `scikit-learn`, `scikit-surprise` ni `scipy` |
| Cero APIs externas | Sin llamadas HTTP, sin servicios en la nube |
| `eigh()` sobre `eig()` | `AᵀA` es simétrica → `eigh()` garantiza eigenvalores reales ordenados |
| `clip(λ, 0)` | Previene `NaN` por errores de punto flotante al calcular `√λ` |
| Umbral `σ > 1e-10` | Evita división por cero al calcular `u_i = Av_i / σ_i` |
| Serialización `.npz` | `np.savez_compressed()` — formato NumPy nativo, sin `joblib` |
| Clipping `[1, 5]` | Las predicciones se limitan al rango válido de calificaciones |

### Parámetros del modelo:

- **`k`** (factores latentes): 50 por defecto. Rango recomendado: 20–100.  
  Mayor `k` → más precisión pero más tiempo de cómputo.
- **Dataset**: MovieLens 100K — 943 usuarios, 1,682 ítems, 100,000 ratings (1–5 estrellas).

---

## 8. Métricas de Evaluación

Para evaluar la calidad de las predicciones se usan dos métricas estándar calculadas sobre las celdas conocidas de la matriz:

**RMSE (Root Mean Square Error):** penaliza más los errores grandes.

$$\text{RMSE} = \sqrt{\frac{1}{|\Omega|} \sum_{(u,i) \in \Omega} (r_{ui} - \hat{r}_{ui})^2}$$

**MAE (Mean Absolute Error):** error promedio en valor absoluto.

$$\text{MAE} = \frac{1}{|\Omega|} \sum_{(u,i) \in \Omega} |r_{ui} - \hat{r}_{ui}|$$

Donde $\Omega$ es el conjunto de pares $(u, i)$ con calificación conocida.

**Benchmarks esperados para MovieLens 100K con SVD (k=50):**

| Métrica | Valor esperado |
|---|---|
| RMSE | ~0.93 – 0.97 |
| MAE  | ~0.73 – 0.76 |