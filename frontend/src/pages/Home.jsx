/**
 * Home.jsx — Página de inicio del Sistema de Recomendación SVD.
 * Sin KNN. Todo centrado en SVD implementado con NumPy.
 */
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../services/api";

const SVD_STEPS = [
  {
    icon: "📊",
    step: "1",
    title: "Matriz de Ratings R",
    desc: "943 usuarios × 1,682 películas. El 93.7% de celdas está vacío — los usuarios solo calificaron algunas películas.",
    detail: "R ∈ ℝ^{943×1682}  ·  densidad: 6.3%",
  },
  {
    icon: "🔄",
    step: "2",
    title: "Normalización por μ_u",
    desc: "Se resta la media de cada usuario solo sobre sus calificaciones reales, eliminando el sesgo individual (usuarios exigentes vs permisivos).",
    detail: "R̃_ui = R_ui − μ_u",
  },
  {
    icon: "🧮",
    step: "3",
    title: "SVD: A = UΣVᵀ",
    desc: "AᵀA → eigenvalores con numpy.linalg.eigh() → σ_i = √λ_i → vectores U y V. Todo desde cero, sin librerías de ML.",
    detail: "U (usuarios) · Σ (importancia) · Vᵀ (películas)",
  },
  {
    icon: "✂️",
    step: "4",
    title: "Truncación k=50",
    desc: "Se conservan los 50 factores latentes más importantes. Esto captura los patrones principales de gusto: géneros, directores, épocas.",
    detail: "R̃ ≈ U_k Σ_k Vᵀ_k",
  },
  {
    icon: "🔮",
    step: "5",
    title: "Reconstrucción R̂",
    desc: "Se reconstruye la matriz completa — incluidas las celdas vacías — y se desnormaliza sumando μ_u. Todas las predicciones quedan en [1, 5].",
    detail: "R̂ = U_k Σ_k Vᵀ_k + μ_u",
  },
  {
    icon: "🎬",
    step: "6",
    title: "Top-N Recomendaciones",
    desc: "Para cada usuario se ordenan las predicciones R̂_ui de mayor a menor, excluyendo las películas que ya calificó.",
    detail: "top-N de R̂_u excl. vistos",
  },
];

export default function Home() {
  const [status, setStatus] = useState(null);

  useEffect(() => {
    api.health()
      .then(() => setStatus("online"))
      .catch(() => setStatus("offline"));
  }, []);

  return (
    <div>
      {/* Hero */}
      <div className="hero">
        <h1 className="hero-title">
          Sistema de <span>Recomendación</span>
          <br />
          con SVD
        </h1>
        <p className="hero-sub">
          Filtrado colaborativo basado en{" "}
          <strong>Descomposición en Valores Singulares</strong> implementada
          desde cero con <strong>NumPy puro</strong>. Sin scikit-learn. Sin
          APIs externas. Dataset MovieLens 100K · IPN ESCOM 2026.
        </p>
        <div className="hero-badges">
          <span className="badge">🐍 Python 3.12</span>
          <span className="badge">🔢 NumPy (SVD manual)</span>
          <span className="badge">⚛️ React + Vite</span>
          <span className="badge">🚀 FastAPI</span>
          <span
            className="badge"
            style={{
              color: status === "online" ? "var(--color-success)" : "var(--color-danger)",
              borderColor: status === "online"
                ? "rgba(16,185,129,0.3)"
                : "rgba(239,68,68,0.3)",
              fontWeight: 600,
            }}
          >
            {status === "online"
              ? "✅ API Online"
              : status === "offline"
              ? "❌ API Offline"
              : "⏳ Conectando..."}
          </span>
        </div>
      </div>

      {/* Stats del dataset */}
      <div className="stat-grid">
        {[
          { label: "Usuarios",         value: "943",    sub: "MovieLens 100K" },
          { label: "Películas",         value: "1,682",  sub: "Ítems únicos" },
          { label: "Ratings",           value: "100K",   sub: "Interacciones reales" },
          { label: "Factores latentes", value: "k=50",   sub: "SVD truncada" },
        ].map(({ label, value, sub }) => (
          <div className="stat-card" key={label}>
            <div className="stat-label">{label}</div>
            <div className="stat-value">{value}</div>
            <div className="stat-sub">{sub}</div>
          </div>
        ))}
      </div>

      {/* Flujo del algoritmo SVD */}
      <div className="card" style={{ marginBottom: "28px" }}>
        <div className="card-header">
          <h2 className="card-title">🔬 ¿Cómo funciona el SVD?</h2>
          <span className="tag tag-svd">A = UΣVᵀ</span>
        </div>
        <p style={{ fontSize: "13px", color: "var(--color-text-muted)", marginBottom: "20px", lineHeight: 1.6 }}>
          El SVD factoriza la matriz de ratings en tres matrices que capturan
          <strong> factores latentes</strong> — características ocultas como "le gustan las
          películas de ciencia ficción de los 80s" — sin que nadie las haya definido
          explícitamente.
        </p>
        <div className="svd-steps-grid">
          {SVD_STEPS.map(({ icon, step, title, desc, detail }) => (
            <div key={step} className="svd-step-card">
              <div className="svd-step-num">{step}</div>
              <div className="svd-step-icon">{icon}</div>
              <h3 className="svd-step-title">{title}</h3>
              <p className="svd-step-desc">{desc}</p>
              <code className="svd-step-formula">{detail}</code>
            </div>
          ))}
        </div>
      </div>

      {/* Info dataset */}
      <div className="card" style={{ marginBottom: "28px" }}>
        <div className="card-header">
          <h2 className="card-title">👥 ¿Qué son los IDs de usuario?</h2>
        </div>
        <p style={{ fontSize: "13px", color: "var(--color-text-muted)", lineHeight: 1.7 }}>
          Los IDs van del <strong>1 al 943</strong> y corresponden a usuarios
          reales y completamente <strong>anonimizados</strong> del dataset{" "}
          <strong>MovieLens 100K</strong> de{" "}
          <em>GroupLens Research, Universidad de Minnesota</em>. Los datos fueron
          recolectados entre <strong>septiembre 1997 y abril 1998</strong>.
          Cada usuario calificó al menos 20 películas en escala del 1 al 5.
        </p>
        <div style={{
          marginTop: "14px",
          padding: "10px 14px",
          background: "rgba(6,182,212,0.07)",
          border: "1px solid rgba(6,182,212,0.2)",
          borderRadius: "var(--radius-sm)",
          fontSize: "12px",
          color: "var(--color-accent)",
        }}>
          💡 En el Dashboard puedes poner cualquier número entre 1 y 943 para ver las
          películas que ese usuario ya calificó y las que el SVD le recomienda.
        </div>
      </div>

      {/* CTAs */}
      <div style={{ display: "flex", gap: "12px" }}>
        <Link to="/dashboard" id="cta-dashboard" className="btn btn-primary">
          🎬 Explorar Dashboard
        </Link>
        <Link to="/analysis" id="cta-analysis" className="btn btn-ghost">
          🧮 Ver Análisis SVD
        </Link>
      </div>
    </div>
  );
}
