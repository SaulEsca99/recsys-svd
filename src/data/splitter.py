"""
Generación de splits train/test para cross-validation.
Usa las particiones oficiales u1–u5 de MovieLens 100K.
"""
import pandas as pd
from pathlib import Path
from typing import Iterator, Tuple
from src.utils.logger import get_logger

logger = get_logger(__name__)


class MovieLensSplitter:
    """
    Usa las 5 particiones oficiales de MovieLens 100K (u1–u5).
    Cada partición tiene 80% train y 20% test.
    """

    COLS = ["user_id", "item_id", "rating", "timestamp"]

    def __init__(self, data_path: str):
        self.data_path = Path(data_path) / "raw"

    def get_kfold_splits(
        self, k: int = 5
    ) -> Iterator[Tuple[pd.DataFrame, pd.DataFrame]]:
        """
        Genera k pares (train, test) usando las particiones oficiales.

        Yields:
            Tuplas (df_train, df_test)
        """
        for fold in range(1, k + 1):
            train_path = self.data_path / f"u{fold}.base"
            test_path = self.data_path / f"u{fold}.test"

            df_train = pd.read_csv(
                train_path,
                sep="\t",
                names=self.COLS,
                dtype={"user_id": int, "item_id": int, "rating": float},
            )
            df_test = pd.read_csv(
                test_path,
                sep="\t",
                names=self.COLS,
                dtype={"user_id": int, "item_id": int, "rating": float},
            )

            logger.info(
                f"Fold {fold}: train={len(df_train):,} | test={len(df_test):,}"
            )
            yield df_train, df_test
