/**
 * Cliente HTTP para la API REST — solo SVD.
 */
import axios from "axios";

const API_BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";

const client = axios.create({
  baseURL: API_BASE,
  timeout: 15_000,
  headers: { "Content-Type": "application/json" },
});

client.interceptors.response.use(
  (r) => r,
  (err) => {
    console.error("API Error:", err.response?.data || err.message);
    return Promise.reject(err);
  }
);

export const api = {
  /** Recomendaciones SVD para un usuario. */
  getRecommendations: async (userId, n = 10) => {
    const { data } = await client.get(`/recommend/${userId}`, { params: { n } });
    return data;
  },

  /** Perfil del usuario: historial de ratings y top películas. */
  getUserProfile: async (userId) => {
    const { data } = await client.get(`/users/${userId}/profile`);
    return data;
  },

  /** Información completa del modelo SVD (métricas, parámetros, pasos). */
  getSVDInfo: async () => {
    const { data } = await client.get("/metrics/svd-info");
    return data;
  },

  /** Health check. */
  health: async () => {
    const { data } = await client.get("/");
    return data;
  },
};
