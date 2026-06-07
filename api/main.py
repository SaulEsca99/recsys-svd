"""
api/main.py
===========
Punto de entrada FastAPI — Sistema de Recomendación SVD.
Sin dependencias de APIs externas.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from api.routers import recommendations, metrics, users
from api.services.model_loader import load_svd_model
from src.utils.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carga el modelo SVD al iniciar la API."""
    logger.info("🚀 Iniciando API — cargando modelo SVD...")
    try:
        app.state.model = load_svd_model("./models_trained")
        logger.info("✅ Modelo SVD listo")
    except FileNotFoundError as e:
        logger.error(f"❌ {e}")
        app.state.model = None
    yield
    logger.info("🛑 Apagando API...")


app = FastAPI(
    title="Sistema de Recomendación — SVD",
    description=(
        "API REST para recomendaciones personalizadas usando "
        "**Descomposición en Valores Singulares (SVD)** implementada "
        "desde cero con NumPy.\n\n"
        "**IPN ESCOM · Ingeniería de Software 2026**"
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(recommendations.router, prefix="/recommend", tags=["Recomendaciones"])
app.include_router(metrics.router,         prefix="/metrics",   tags=["Métricas"])
app.include_router(users.router,           prefix="/users",     tags=["Usuarios"])


@app.get("/", tags=["Health"])
async def health_check():
    return {
        "status": "ok",
        "model":  "SVD (NumPy)",
        "message": "Sistema de Recomendación SVD activo ✅",
    }
