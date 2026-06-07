/**
 * Buscador de usuario por ID con autocompletado.
 */
import { useState } from "react";

export default function SearchUser({ onSearch, loading }) {
  const [value, setValue] = useState("");

  const handleSubmit = (e) => {
    e.preventDefault();
    const uid = parseInt(value.trim(), 10);
    if (!isNaN(uid) && uid > 0) {
      onSearch(uid);
    }
  };

  return (
    <form onSubmit={handleSubmit} style={{ marginBottom: "24px" }}>
      <p
        style={{
          fontSize: "12px",
          color: "var(--color-text-dim)",
          marginBottom: "8px",
          fontWeight: 500,
        }}
      >
        ID DE USUARIO (1 – 943)
      </p>
      <div className="input-group">
        <input
          id="search-user-input"
          className="input"
          type="number"
          min="1"
          max="943"
          placeholder="Ej: 196"
          value={value}
          onChange={(e) => setValue(e.target.value)}
          style={{ maxWidth: "200px" }}
        />
        <button
          id="search-user-btn"
          className="btn btn-primary"
          type="submit"
          disabled={loading || !value}
        >
          {loading ? (
            <>
              <span className="spinner" style={{ width: 16, height: 16 }} />
              Buscando...
            </>
          ) : (
            <>🔍 Recomendar</>
          )}
        </button>
      </div>
    </form>
  );
}
