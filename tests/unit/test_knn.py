"""
Pruebas unitarias para KNNRecommender.
Ejecutar con: pytest tests/unit/test_knn.py -v
"""
import pytest
import pandas as pd
from src.models.knn_model import KNNRecommender


@pytest.fixture
def sample_ratings() -> pd.DataFrame:
    """Dataset mínimo de prueba."""
    return pd.DataFrame(
        {
            "user_id": [1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 5],
            "item_id": [1, 2, 3, 1, 2, 2, 3, 1, 3, 1, 2, 3],
            "rating": [5, 3, 4, 4, 2, 5, 3, 1, 4, 3, 4, 5],
        }
    )


@pytest.fixture
def trained_knn(sample_ratings) -> KNNRecommender:
    model = KNNRecommender(variant="user_based", k=3)
    model.train(sample_ratings)
    return model


class TestKNNRecommender:

    def test_train_does_not_raise(self, sample_ratings):
        model = KNNRecommender(k=2)
        model.train(sample_ratings)

    def test_predict_returns_float_in_range(self, trained_knn):
        pred = trained_knn.predict(user_id=1, item_id=2)
        assert isinstance(pred, float)
        assert 1.0 <= pred <= 5.0

    def test_recommend_returns_n_items(self, trained_knn):
        recs = trained_knn.recommend(user_id=1, n=2)
        assert len(recs) <= 2
        assert all(isinstance(r[0], int) for r in recs)
        assert all(isinstance(r[1], float) for r in recs)

    def test_recommend_excludes_seen_items(self, trained_knn, sample_ratings):
        user_id = 1
        seen = set(
            sample_ratings[sample_ratings["user_id"] == user_id]["item_id"]
        )
        recs = trained_knn.recommend(user_id=user_id, n=10)
        recommended_items = {r[0] for r in recs}
        assert recommended_items.isdisjoint(seen), (
            "Las recomendaciones incluyen ítems ya vistos"
        )

    def test_recommend_sorted_desc(self, trained_knn):
        recs = trained_knn.recommend(user_id=2, n=5)
        ratings = [r[1] for r in recs]
        assert ratings == sorted(ratings, reverse=True)

    def test_untrained_model_raises(self):
        model = KNNRecommender()
        with pytest.raises(RuntimeError, match="no ha sido entrenado"):
            model.predict(user_id=1, item_id=1)

    def test_item_based_variant(self, sample_ratings):
        model = KNNRecommender(variant="item_based", k=2)
        model.train(sample_ratings)
        pred = model.predict(user_id=1, item_id=2)
        assert 1.0 <= pred <= 5.0
