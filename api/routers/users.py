"""
api/routers/users.py
====================
Endpoints de usuarios — usa el modelo ya cargado en memoria.
"""
import numpy as np
from fastapi import APIRouter, HTTPException, Request

router = APIRouter()


@router.get(
    "/{user_id}/profile",
    summary="Perfil y historial de un usuario",
    description=(
        "Devuelve el perfil del usuario: cuántas películas ha calificado, "
        "su calificación promedio y su top-5 de películas mejor valoradas. "
        "Los IDs provienen del dataset **MovieLens 100K** (943 usuarios reales anonimizados)."
    ),
)
async def get_user_profile(user_id: int, request: Request):
    """
    Retorna el historial de calificaciones reales del usuario.
    Útil para entender POR QUÉ el SVD genera esas recomendaciones.
    """
    model = request.app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="Modelo no disponible.")

    if user_id not in model["user_map"]:
        raise HTTPException(
            status_code=404,
            detail=f"Usuario {user_id} no encontrado. Rango válido: 1–943.",
        )

    user_idx    = model["user_map"][user_id]
    R_original  = model["R_original"]
    item_titles = model["item_titles"]
    item_map_inv = model["item_map_inv"]

    row         = R_original[user_idx, :]
    rated_mask  = row != 0
    rated_cols  = np.where(rated_mask)[0]

    if len(rated_cols) == 0:
        raise HTTPException(status_code=404, detail="Usuario sin calificaciones.")

    # Estadísticas básicas
    ratings_given = [float(row[c]) for c in rated_cols]
    n_rated   = len(ratings_given)
    avg_rating = float(np.mean(ratings_given))

    # Top-5 películas más valoradas por el usuario
    top_idx = rated_cols[np.argsort(row[rated_cols])[::-1][:5]]
    top_rated = [
        {
            "item_id": item_map_inv[int(c)],
            "title":   item_titles.get(item_map_inv[int(c)], f"Ítem #{item_map_inv[int(c)]}"),
            "rating":  float(row[c]),
        }
        for c in top_idx
    ]

    # Distribución de ratings
    rating_dist = {}
    for r in ratings_given:
        key = str(int(r))
        rating_dist[key] = rating_dist.get(key, 0) + 1

    return {
        "user_id":     user_id,
        "n_rated":     n_rated,
        "avg_rating":  round(avg_rating, 3),
        "rating_dist": rating_dist,
        "top_rated":   top_rated,
        "dataset_note": (
            "Este ID pertenece al dataset MovieLens 100K de GroupLens Research "
            "(Universidad de Minnesota). Los datos son reales pero completamente "
            "anonimizados. Los usuarios calificaron películas entre 1994–1998."
        ),
    }


@router.get(
    "",
    summary="Información del dataset de usuarios",
)
async def dataset_info(request: Request):
    """Retorna información general sobre los usuarios del dataset."""
    model = request.app.state.model
    n_users = len(model["user_map"]) if model else 0
    return {
        "total_users": n_users,
        "id_range":    "1 – 943",
        "dataset":     "MovieLens 100K",
        "source":      "GroupLens Research, Universidad de Minnesota",
        "period":      "Septiembre 1997 – Abril 1998",
        "note":        "Datos de calificaciones reales y anonimizados.",
    }
