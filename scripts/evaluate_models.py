"""
Script de evaluación comparativa completa.
Ejecutar con: python scripts/evaluate_models.py
"""
import sys
import json
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.knn_model import KNNRecommender
from src.models.svd_model import SVDRecommender
from src.evaluation.cross_validator import run_cross_validation
from src.utils.config import Config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main():
    configs = [
        {
            "name": "KNN User-Based",
            "model_class": KNNRecommender,
            "model_kwargs": {
                "variant": "user_based",
                "k": 40,
                "sim_metric": "pearson_baseline",
            },
        },
        {
            "name": "KNN Item-Based",
            "model_class": KNNRecommender,
            "model_kwargs": {
                "variant": "item_based",
                "k": 40,
                "sim_metric": "pearson_baseline",
            },
        },
        {
            "name": "SVD",
            "model_class": SVDRecommender,
            "model_kwargs": {
                "n_factors": 100,
                "n_epochs": 20,
                "lr_all": 0.005,
                "reg_all": 0.02,
            },
        },
    ]

    results = {}
    for cfg in configs:
        logger.info(f"\n{'=' * 60}")
        logger.info(f"Evaluando: {cfg['name']}")
        summary = run_cross_validation(
            model_class=cfg["model_class"],
            model_kwargs=cfg["model_kwargs"],
            data_path=Config.DATA_PATH,
            k=5,
        )
        results[cfg["name"]] = summary

    # Imprimir tabla final
    print("\n" + "=" * 70)
    print(f"{'TABLA COMPARATIVA FINAL':^70}")
    print("=" * 70)
    print(
        f"{'Modelo':<22} {'RMSE (mean)':<14} {'RMSE (std)':<12} "
        f"{'MAE (mean)':<13} {'MAE (std)'}"
    )
    print("-" * 70)
    for name, res in results.items():
        print(
            f"{name:<22} {res['rmse_mean']:<14.4f} {res['rmse_std']:<12.4f} "
            f"{res['mae_mean']:<13.4f} {res['mae_std']:.4f}"
        )
    print("=" * 70)

    # Guardar resultados
    Path("docs").mkdir(exist_ok=True)
    output_path = f"docs/resultados_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"\n✅ Resultados guardados en {output_path}")


if __name__ == "__main__":
    main()
