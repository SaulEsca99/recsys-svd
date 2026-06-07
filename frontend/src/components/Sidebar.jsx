/**
 * Sidebar de navegación — sistema de recomendación SVD.
 */
import { NavLink } from "react-router-dom";

const NAV_ITEMS = [
  { to: "/",          icon: "🏠", label: "Inicio"     },
  { to: "/dashboard", icon: "🎬", label: "Dashboard"  },
  { to: "/analysis",  icon: "🧮", label: "Análisis SVD" },
];

export default function Sidebar() {
  return (
    <aside className="sidebar">
      <div className="sidebar-logo">
        <div className="logo-icon">🧮</div>
        <div>
          <div className="logo-text">RecSys SVD</div>
          <div className="logo-sub">IPN ESCOM · 2026</div>
        </div>
      </div>

      <p className="nav-label">Navegación</p>
      {NAV_ITEMS.map(({ to, icon, label }) => (
        <NavLink
          key={to}
          to={to}
          end={to === "/"}
          id={`nav-${label.toLowerCase().replace(/\s/g, "-")}`}
          className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}
        >
          <span className="nav-icon">{icon}</span>
          {label}
        </NavLink>
      ))}

      <div style={{ marginTop: "auto", padding: "0 8px" }}>
        <div style={{
          padding: "12px",
          background: "rgba(99,102,241,0.1)",
          border: "1px solid rgba(99,102,241,0.2)",
          borderRadius: "var(--radius-sm)",
          fontSize: "11px",
          color: "var(--color-text-muted)",
          lineHeight: 1.6,
        }}>
          <strong style={{ color: "var(--color-primary-h)" }}>MovieLens 100K</strong>
          <br />943 usuarios · 1,682 películas
          <br />100,000 ratings · SVD k=50
        </div>
      </div>
    </aside>
  );
}
