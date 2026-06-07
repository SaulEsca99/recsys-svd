"""
model_loader.py
===============
Carga el modelo SVD serializado (.npz) al iniciar la API.
Sin dependencias externas — solo NumPy.
"""

import numpy as np
from pathlib import Path
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Instancia global del modelo cargado
_model_data: dict | None = None


def load_svd_model(models_path: str = "./models_trained") -> dict:
    """
    Carga el modelo SVD desde svd_model.npz.

    Returns
    -------
    dict con claves:
        R_hat, R_original, user_means,
        user_map {uid → idx}, item_map {iid → idx},
        item_map_inv {idx → iid}, item_titles {iid → title}, k
    """
    global _model_data
    if _model_data is not None:
        return _model_data

    npz_path = Path(models_path) / "svd_model.npz"
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Modelo no encontrado: {npz_path}\n"
            "Ejecuta primero: python scripts/train_svd.py"
        )

    data = np.load(npz_path, allow_pickle=False)

    user_ids  = data["user_ids"].tolist()
    item_ids  = data["item_ids"].tolist()
    t_ids     = data["item_titles_ids"].tolist()
    t_vals    = data["item_titles_values"].tolist()

    user_map      = {int(uid): i for i, uid in enumerate(user_ids)}
    item_map      = {int(iid): i for i, iid in enumerate(item_ids)}
    item_map_inv  = {i: int(iid) for i, iid in enumerate(item_ids)}
    item_titles   = {int(iid): title for iid, title in zip(t_ids, t_vals)}

    _model_data = {
        "R_hat":        data["R_hat"],
        "R_original":   data["R_original"],
        "user_means":   data["user_means"],
        "user_map":     user_map,
        "item_map":     item_map,
        "item_map_inv": item_map_inv,
        "item_titles":  item_titles,
        "k":            int(data["k"][0]),
    }

    logger.info(
        f"✅ Modelo SVD cargado | "
        f"k={_model_data['k']} | "
        f"{len(user_map)} usuarios | {len(item_map)} ítems"
    )
    return _model_data
