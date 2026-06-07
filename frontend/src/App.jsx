/**
 * App root — Sistema de Recomendación SVD.
 */
import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom";
import Sidebar from "./components/Sidebar";
import Home from "./pages/Home";
import Dashboard from "./pages/Dashboard";
import SVDAnalysis from "./pages/SVDAnalysis";

export default function App() {
  return (
    <BrowserRouter>
      <div className="app-layout">
        <Sidebar />
        <main className="main-content">
          <Routes>
            <Route path="/"           element={<Home />} />
            <Route path="/dashboard"  element={<Dashboard />} />
            <Route path="/analysis"   element={<SVDAnalysis />} />
            {/* Redirección de la ruta vieja */}
            <Route path="/comparison" element={<Navigate to="/analysis" replace />} />
          </Routes>
        </main>
      </div>
    </BrowserRouter>
  );
}
