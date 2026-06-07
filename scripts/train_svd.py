"""
train_svd.py
============
Script principal de entrenamiento del SVD.

Uso:
    python scripts/train_svd.py
    python scripts/train_svd.py --k 50 --data ./data/raw

El modelo serializado se guarda en models_trained/svd_model.npz
(formato NumPy nativo, sin dependencia de joblib ni pickle externo).
"""

import argparse
import sys
import time
import numpy as np
from pathlib import Path

# Asegurar que src/ esté en el path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.svd_engine import SVDRecommender, load_ratings, load_item_titles


def main(k: int = 50, data_path: str = "./data/raw"):
    data_dir = Path(data_path)

    ratings_file = data_dir / "u.data"
    items_file   = data_dir / "u.item"

    if not ratings_file.exists():
        print(f"❌ No se encontró {ratings_file}")
        print("   Ejecuta primero: bash scripts/download_data.sh")
        sys.exit(1)

    print("="*60)
    print("  TRAIN SVD — Sistema de Recomendación")
    print(f"  k = {k} factores latentes")
    print("="*60)

    t0 = time.perf_counter()

    # 1. Cargar datos
    print("\n📂 Cargando dataset MovieLens 100K...")
    R, user_map, item_map = load_ratings(ratings_file)

    # 2. Cargar títulos
    print("📂 Cargando títulos de ítems...")
    item_titles = load_item_titles(items_file) if items_file.exists() else {}

    # 3. Entrenar
    model = SVDRecommender(k=k)
    model.item_titles = item_titles
    model.fit(R, user_map, item_map)

    # 4. Guardar modelo (formato .npz de NumPy — sin APIs externas)
    out_dir = Path("models_trained")
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / "svd_model.npz"

    np.savez_compressed(
        out_file,
        U          = model.U,
        sigma      = model.sigma,
        Vt         = model.Vt,
        R_hat      = model.R_hat,
        R_original = model.R_original,
        user_means = model.user_means,
        user_ids   = np.array(list(user_map.keys())),
        item_ids   = np.array(list(item_map.keys())),
        item_titles_ids    = np.array(list(item_titles.keys())),
        item_titles_values = np.array(list(item_titles.values())),
        k          = np.array([k]),
    )

    elapsed = time.perf_counter() - t0
    size_mb = out_file.stat().st_size / 1_024 / 1_024
    print(f"\n✅ Modelo guardado en {out_file} ({size_mb:.1f} MB)")
    print(f"⏱️  Tiempo total: {elapsed:.1f}s")

    # 5. Demo rápida
    print("\n📋 Demo — Top-10 para usuario #196:")
    recs = model.recommend(196, n=10)
    for i, r in enumerate(recs, 1):
        print(f"  {i:2}. [{r['predicted_rating']:.3f}] {r['title']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--k",    type=int, default=50,          help="Factores latentes (default: 50)")
    parser.add_argument("--data", type=str, default="./data/raw", help="Ruta al directorio raw/")
    args = parser.parse_args()
    main(k=args.k, data_path=args.data)
