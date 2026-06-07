/**
 * SVDAnalysis.jsx — Análisis completo del modelo SVD.
 * Sin KNN. Métricas reales, pasos del algoritmo, benchmarks académicos.
 */
import { useEffect, useState } from "react";
import { api } from "../services/api";

const BENCHMARK = [
  {
    model: "SVD NumPy (este proyecto, k=50)",
    rmse: "~0.93–0.97",
    mae: "~0.73–0.76",
    ref: "context.md §8",
    highlight: true,
  },
  {
    model: "SVD++ (variante avanzada)",
    rmse: "~0.919",
    mae: "~0.722",
    ref: "Koren et al., 2009",
    highlight: false,
  },
  {
    model: "SVD SGD (Surprise, k=100)",
    rmse: "~0.934",
    mae: "~0.737",
    ref: "Hug, 2020",
    highlight: false,
  },
  {
    model: "Baseline (media global)",
    rmse: "~1.050",
    mae: "~0.850",
    ref: "Referencia inferior",
    highlight: false,
  },
];

function InfoPill({ label, value, accent }) {
  return (
    <div style={{
      padding: "12px 16px",
      background: "var(--color-surface-2)",
      border: `1px solid ${accent ? "rgba(6,182,212,0.3)" : "var(--color-border)"}`,
      borderRadius: "var(--radius-md)",
      textAlign: "center",
    }}>
      <div style={{ fontSize: "11px", color: "var(--color-text-dim)", marginBottom: "4px", textTransform: "uppercase", letterSpacing: "0.08em" }}>
        {label}
      </div>
      <div style={{ fontSize: "20px", fontWeight: 700, color: accent ? "var(--color-accent)" : "var(--color-primary-h)" }}>
        {value}
      </div>
    </div>
  );
}

export default function SVDAnalysis() {
  const [info, setInfo]       = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError]     = useState(null);

  useEffect(() => {
    api.getSVDInfo()
      .then(setInfo)
      .catch(() => setError("No se pudo cargar la información del modelo."))
      .finally(() => setLoading(false));
  }, []);

  return (
    <div>
      <div className="page-header">
        <h1 className="page-title">Análisis del Modelo SVD</h1>
        <p className="page-subtitle">
          Métricas reales del modelo entrenado, pasos del algoritmo y
          comparación con benchmarks académicos publicados.
        </p>
      </div>

      {/* Métricas del modelo cargado */}
      <div className="card" style={{ marginBottom: "20px" }}>
        <div className="card-header">
          <h2 className="card-title">📊 Información del Modelo Activo</h2>
          <span className="tag tag-svd">Live</span>
        </div>

        {loading && (
          <div className="loading-spinner">
            <div className="spinner" />
            <span>Calculando métricas...</span>
          </div>
        )}

        {error && <div className="error-msg">⚠️ {error}</div>}

        {info && (
          <>
            {/* Pills de métricas */}
            <div style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(130px, 1fr))",
              gap: "12px",
              marginBottom: "20px",
            }}>
              <InfoPill label="Factores k"     value={info.k_factors}             />
              <InfoPill label="Usuarios"        value={info.n_users?.toLocaleString()} />
              <InfoPill label="Películas"       value={info.n_items?.toLocaleString()} />
              <InfoPill label="Ratings"         value={info.n_ratings?.toLocaleString()} />
              <InfoPill label="Densidad"        value={`${info.density_pct}%`}     />
              <InfoPill label="RMSE (train)"    value={info.train_rmse}  accent    />
              <InfoPill label="MAE (train)"     value={info.train_mae}   accent    />
            </div>

            {/* Nota sobre el RMSE */}
            <div style={{
              padding: "10px 14px",
              background: "rgba(245,158,11,0.08)",
              border: "1px solid rgba(245,158,11,0.2)",
              borderRadius: "var(--radius-sm)",
              fontSize: "12px",
              color: "var(--color-warning)",
              marginBottom: "20px",
            }}>
              ⚠️ <strong>RMSE y MAE de entrenamiento</strong> — calculados sobre las celdas conocidas
              de la misma matriz usada para entrenar (optimista). Para una evaluación rigurosa
              se recomienda validación cruzada 5-fold con las particiones u1–u5 del dataset.
            </div>

            {/* Implementación */}
            <div>
              <p className="stat-label" style={{ marginBottom: "10px" }}>Implementación</p>
              <p style={{ fontSize: "13px", color: "var(--color-text-muted)", marginBottom: "12px" }}>
                <strong style={{ color: "var(--color-text)" }}>{info.model}</strong>
                <br />
                {info.algorithm}
              </p>
            </div>
          </>
        )}
      </div>

      {/* Pasos del algoritmo */}
      {info?.steps && (
        <div className="card" style={{ marginBottom: "20px" }}>
          <div className="card-header">
            <h2 className="card-title">🔬 Pasos del Algoritmo</h2>
            <code style={{
              fontFamily: "var(--font-mono)",
              fontSize: "11px",
              color: "var(--color-accent)",
              background: "rgba(6,182,212,0.1)",
              padding: "3px 8px",
              borderRadius: "99px",
            }}>
              numpy.linalg.eigh()
            </code>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
            {info.steps.map((step, i) => (
              <div key={i} style={{
                display: "flex",
                gap: "12px",
                padding: "10px 14px",
                background: "var(--color-surface-2)",
                borderRadius: "var(--radius-sm)",
                fontSize: "13px",
                borderLeft: "3px solid var(--color-primary)",
              }}>
                <span style={{
                  color: "var(--color-primary-h)",
                  fontWeight: 700,
                  fontFamily: "var(--font-mono)",
                  fontSize: "12px",
                  flexShrink: 0,
                }}>
                  {String(i + 1).padStart(2, "0")}
                </span>
                <span style={{ color: "var(--color-text-muted)" }}>{step}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Benchmarks académicos */}
      <div className="card">
        <div className="card-header">
          <h2 className="card-title">📚 Benchmarks de Referencia</h2>
          <span style={{ fontSize: "11px", color: "var(--color-text-dim)" }}>
            MovieLens 100K · 5-fold CV
          </span>
        </div>
        <div style={{ overflowX: "auto" }}>
          <table className="comparison-table">
            <thead>
              <tr>
                <th>Modelo</th>
                <th>RMSE Esperado</th>
                <th>MAE Esperado</th>
                <th>Referencia</th>
              </tr>
            </thead>
            <tbody>
              {BENCHMARK.map(({ model, rmse, mae, ref, highlight }) => (
                <tr key={model} style={highlight ? {
                  background: "rgba(99,102,241,0.08)",
                } : {}}>
                  <td style={{ fontWeight: highlight ? 700 : 500, color: highlight ? "var(--color-primary-h)" : undefined }}>
                    {highlight ? "⭐ " : ""}{model}
                  </td>
                  <td>
                    <span className={`metric-badge ${parseFloat(rmse) < 0.95 ? "good" : "mid"}`}>
                      {rmse}
                    </span>
                  </td>
                  <td>
                    <span className={`metric-badge ${parseFloat(mae) < 0.75 ? "good" : "mid"}`}>
                      {mae}
                    </span>
                  </td>
                  <td style={{ fontSize: 12, color: "var(--color-text-dim)" }}>{ref}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p style={{ fontSize: "12px", color: "var(--color-text-dim)", marginTop: "14px" }}>
          📖 Koren, Y., Bell, R., Volinsky, C. (2009).{" "}
          <em>Matrix Factorization Techniques for Recommender Systems.</em>{" "}
          Computer, 42(8), 30–37.
        </p>
      </div>
    </div>
  );
}
