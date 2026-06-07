/**
 * Dashboard.jsx — Recomendaciones SVD con contexto completo.
 *
 * Muestra:
 *  1. Explicación del ID de usuario y del dataset
 *  2. Historial del usuario (qué ya calificó)
 *  3. Recomendaciones SVD con explicación de por qué se recomienda cada una
 */
import { useState } from "react";
import SearchUser from "../components/SearchUser";
import RecommendationList from "../components/RecommendationList";
import { api } from "../services/api";

// Explicación del factor latente (genérica pero educativa)
function SVDExplanationBox({ userId, profile }) {
  if (!profile) return null;
  const topTitle = profile.top_rated?.[0]?.title ?? "películas";
  const avg = profile.avg_rating?.toFixed(1) ?? "?";

  return (
    <div style={{
      padding: "16px",
      background: "rgba(99,102,241,0.07)",
      border: "1px solid rgba(99,102,241,0.2)",
      borderRadius: "var(--radius-md)",
      fontSize: "13px",
      lineHeight: 1.7,
      color: "var(--color-text-muted)",
    }}>
      <p style={{ marginBottom: "8px" }}>
        <strong style={{ color: "var(--color-primary-h)" }}>
          🧮 ¿Por qué estas recomendaciones?
        </strong>
      </p>
      <p>
        El SVD analizó las {profile.n_rated} calificaciones del usuario #{userId}
        (promedio: ⭐ {avg}/5) y construyó un{" "}
        <strong>vector de perfil latente</strong> en un espacio de{" "}
        <strong>k=50 dimensiones</strong>. Cada dimensión representa un patrón
        oculto (género, época, director, tono...) aprendido automáticamente de
        los 100,000 ratings del dataset.
      </p>
      <p style={{ marginTop: "8px" }}>
        Luego multiplicó ese perfil con los perfiles latentes de las{" "}
        <strong>1,682 películas</strong> para predecir qué rating daría a cada
        una no vista — y ordenó las mejores predicciones.
      </p>
      <p style={{ marginTop: "8px", fontSize: "12px", color: "var(--color-text-dim)" }}>
        Fórmula: <code style={{ fontFamily: "var(--font-mono)", color: "var(--color-accent)" }}>
          r̂_ui = (U_k · Σ_k · Vᵀ_k)[u, i] + μ_u
        </code>
      </p>
    </div>
  );
}

function UserProfilePanel({ profile, userId }) {
  if (!profile) return null;

  const dist = profile.rating_dist ?? {};
  const stars = [5, 4, 3, 2, 1];

  return (
    <div className="card" style={{ marginBottom: "20px" }}>
      <div className="card-header">
        <h2 className="card-title">📽️ Historial del Usuario #{userId}</h2>
        <span className="tag tag-svd">{profile.n_rated} ratings</span>
      </div>

      {/* Stats del usuario */}
      <div style={{ display: "flex", gap: "24px", marginBottom: "16px", flexWrap: "wrap" }}>
        <div>
          <div className="stat-label">Películas calificadas</div>
          <div style={{ fontSize: "22px", fontWeight: 700, color: "var(--color-text)" }}>
            {profile.n_rated}
          </div>
        </div>
        <div>
          <div className="stat-label">Rating promedio</div>
          <div style={{ fontSize: "22px", fontWeight: 700, color: "var(--color-accent)" }}>
            ⭐ {profile.avg_rating?.toFixed(2)}
          </div>
        </div>
        <div>
          <div className="stat-label">Dataset</div>
          <div style={{ fontSize: "13px", fontWeight: 500, color: "var(--color-text-muted)", paddingTop: "4px" }}>
            MovieLens 100K
          </div>
        </div>
      </div>

      {/* Distribución de ratings */}
      <div style={{ marginBottom: "16px" }}>
        <p className="stat-label" style={{ marginBottom: "8px" }}>Distribución de ratings</p>
        <div style={{ display: "flex", flexDirection: "column", gap: "4px" }}>
          {stars.map((s) => {
            const count = dist[String(s)] ?? 0;
            const pct   = profile.n_rated > 0 ? (count / profile.n_rated) * 100 : 0;
            return (
              <div key={s} style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                <span style={{ fontSize: "12px", width: "28px", textAlign: "right", color: "var(--color-text-muted)" }}>
                  {s}★
                </span>
                <div style={{
                  flex: 1, height: "8px",
                  background: "var(--color-surface-2)",
                  borderRadius: "99px", overflow: "hidden",
                }}>
                  <div style={{
                    width: `${pct}%`, height: "100%",
                    background: s >= 4
                      ? "var(--gradient-accent)"
                      : s === 3
                      ? "var(--gradient-primary)"
                      : "rgba(239,68,68,0.6)",
                    borderRadius: "99px",
                    transition: "width 0.6s ease-out",
                  }} />
                </div>
                <span style={{ fontSize: "11px", color: "var(--color-text-dim)", width: "32px" }}>
                  {count}
                </span>
              </div>
            );
          })}
        </div>
      </div>

      {/* Top-5 películas más valoradas */}
      {profile.top_rated?.length > 0 && (
        <div>
          <p className="stat-label" style={{ marginBottom: "8px" }}>
            🏆 Sus 5 películas favoritas (ya calificadas)
          </p>
          <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
            {profile.top_rated.map((m, i) => (
              <div key={m.item_id} style={{
                display: "flex", alignItems: "center", gap: "10px",
                padding: "8px 12px",
                background: "var(--color-surface-2)",
                borderRadius: "var(--radius-sm)",
                fontSize: "13px",
              }}>
                <span style={{
                  width: "22px", height: "22px", borderRadius: "50%",
                  background: "var(--gradient-accent)",
                  display: "flex", alignItems: "center", justifyContent: "center",
                  fontSize: "11px", fontWeight: 700, color: "#fff",
                  flexShrink: 0,
                }}>
                  {i + 1}
                </span>
                <span style={{ flex: 1, color: "var(--color-text)" }}>{m.title}</span>
                <span style={{ color: "var(--color-accent)", fontWeight: 700 }}>
                  ⭐ {m.rating}
                </span>
              </div>
            ))}
          </div>
          <p style={{
            fontSize: "11px", color: "var(--color-text-dim)",
            marginTop: "10px", fontStyle: "italic",
          }}>
            {profile.dataset_note}
          </p>
        </div>
      )}
    </div>
  );
}

export default function Dashboard() {
  const [n, setN]             = useState(10);
  const [recs, setRecs]       = useState(null);
  const [profile, setProfile] = useState(null);
  const [userId, setUserId]   = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError]     = useState(null);

  const handleSearch = async (uid) => {
    setLoading(true);
    setError(null);
    setUserId(uid);
    setProfile(null);
    setRecs(null);

    try {
      // Llamadas paralelas: recomendaciones + perfil del usuario
      const [recData, profileData] = await Promise.all([
        api.getRecommendations(uid, n),
        api.getUserProfile(uid),
      ]);
      setRecs(recData.recommendations);
      setProfile(profileData);
    } catch (err) {
      setError(
        err.response?.data?.detail ||
        "No se pudo conectar con la API. ¿Está ejecutándose el servidor?"
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      {/* Header */}
      <div className="page-header">
        <h1 className="page-title">Dashboard de Recomendaciones</h1>
        <p className="page-subtitle">
          Recomendaciones personalizadas usando{" "}
          <strong style={{ color: "var(--color-primary-h)" }}>
            SVD implementado desde cero con NumPy
          </strong>
          . Ingresa cualquier ID del 1 al 943.
        </p>
      </div>

      {/* Panel de búsqueda */}
      <div className="card" style={{ marginBottom: "20px" }}>
        <div className="card-header" style={{ marginBottom: "16px" }}>
          <h2 className="card-title">🔍 Buscar usuario</h2>
          <span className="tag tag-svd">MovieLens 100K</span>
        </div>

        {/* Info dataset */}
        <div style={{
          padding: "12px 14px",
          background: "rgba(6,182,212,0.07)",
          border: "1px solid rgba(6,182,212,0.15)",
          borderRadius: "var(--radius-sm)",
          fontSize: "12px",
          color: "var(--color-text-muted)",
          marginBottom: "16px",
          lineHeight: 1.6,
        }}>
          <strong style={{ color: "var(--color-accent)" }}>¿Qué es el ID de usuario?</strong>
          {" "}Los IDs del <strong>1 al 943</strong> corresponden a usuarios reales
          y anonimizados del dataset <strong>MovieLens 100K</strong> (GroupLens Research,
          U. de Minnesota, 1997–1998). Cada uno calificó al menos 20 películas entre 1 y 5 estrellas.
        </div>

        <div style={{ display: "flex", gap: "16px", flexWrap: "wrap", alignItems: "flex-end" }}>
          <div style={{ flex: 1, minWidth: "200px" }}>
            <SearchUser onSearch={handleSearch} loading={loading} />
          </div>
          <div>
            <p className="stat-label" style={{ marginBottom: "6px" }}>Cantidad</p>
            <select
              id="select-n"
              value={n}
              onChange={(e) => setN(parseInt(e.target.value))}
              className="input"
              style={{ width: "130px" }}
            >
              {[5, 10, 15, 20].map((v) => (
                <option key={v} value={v}>{v} películas</option>
              ))}
            </select>
          </div>
        </div>

        {/* Fórmula SVD */}
        <div style={{
          marginTop: "14px",
          padding: "10px 14px",
          background: "rgba(99,102,241,0.07)",
          border: "1px solid rgba(99,102,241,0.2)",
          borderRadius: "var(--radius-sm)",
          fontSize: "12px",
          color: "var(--color-text-muted)",
          display: "flex", alignItems: "center", gap: "8px",
        }}>
          <span style={{ fontSize: "16px" }}>🧮</span>
          <span>
            Modelo:{" "}
            <strong style={{ color: "var(--color-primary-h)" }}>SVD</strong>
            {" · "}A = UΣVᵀ · k=50 factores latentes ·{" "}
            <code style={{ fontFamily: "var(--font-mono)", color: "var(--color-accent)" }}>
              numpy.linalg.eigh()
            </code>
          </span>
        </div>
      </div>

      {/* Perfil del usuario */}
      {(profile || (loading && userId)) && (
        <UserProfilePanel profile={profile} userId={userId} />
      )}

      {/* Explicación SVD */}
      {profile && recs && (
        <div style={{ marginBottom: "20px" }}>
          <SVDExplanationBox userId={userId} profile={profile} />
        </div>
      )}

      {/* Lista de recomendaciones */}
      <div className="card">
        <div className="card-header">
          <h2 className="card-title">
            {userId && recs
              ? `Top ${n} recomendaciones para Usuario #${userId}`
              : "Recomendaciones"}
          </h2>
          {recs && (
            <span className="tag tag-svd">{recs.length} resultados</span>
          )}
        </div>
        <RecommendationList
          recommendations={recs}
          loading={loading}
          error={error}
        />
      </div>
    </div>
  );
}
