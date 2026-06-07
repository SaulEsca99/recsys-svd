/**
 * Lista de recomendaciones — sin APIs externas.
 * Datos 100% locales desde el modelo SVD.
 */
export default function RecommendationList({ recommendations, algo, loading, error }) {
  if (loading) {
    return (
      <div className="loading-spinner">
        <div className="spinner" />
        <span>Calculando con SVD...</span>
      </div>
    );
  }

  if (error) {
    return <div className="error-msg">⚠️ {error}</div>;
  }

  if (!recommendations || recommendations.length === 0) {
    return (
      <div className="empty-state">
        <div className="empty-state-icon">🎬</div>
        <div className="empty-state-text">
          Ingresa un ID de usuario (1–943) para ver sus recomendaciones.
        </div>
      </div>
    );
  }

  return (
    <div className="rec-list">
      {recommendations.map((rec, idx) => {
        const pct = ((rec.predicted_rating - 1) / 4) * 100;
        return (
          <div
            key={rec.item_id}
            className="rec-item"
            style={{ animationDelay: `${idx * 40}ms` }}
          >
            {/* Rank */}
            <div className="rec-rank">{idx + 1}</div>

            {/* Título e ID */}
            <div className="rec-title">
              {rec.title}
              <div style={{ fontSize: "11px", color: "var(--color-text-dim)", marginTop: "2px" }}>
                Item ID: {rec.item_id}
              </div>
            </div>

            {/* Barra de rating */}
            <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
              <div className="rating-bar">
                <div className="rating-fill" style={{ width: `${pct}%` }} />
              </div>
              <div className="rec-rating">⭐ {rec.predicted_rating.toFixed(2)}</div>
            </div>
          </div>
        );
      })}
    </div>
  );
}
