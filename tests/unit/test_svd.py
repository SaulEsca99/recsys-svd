"""
Pruebas unitarias para SVDRecommender.
Ejecutar con: pytest tests/unit/test_svd.py -v
"""
import pytest
import pandas as pd
from src.models.svd_model import SVDRecommender


@pytest.fixture
def sample_ratings() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": [1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 5],
            "item_id": [1, 2, 3, 1, 2, 2, 3, 1, 3, 1, 2, 3],
            "rating": [5, 3, 4, 4, 2, 5, 3, 1, 4, 3, 4, 5],
        }
    )


@pytest.fixture
def trained_svd(sample_ratings) -> SVDRecommender:
    model = SVDRecommender(n_factors=10, n_epochs=5, random_state=42)
    model.train(sample_ratings)
    return model


class TestSVDRecommender:

    def test_train_does_not_raise(self, sample_ratings):
        model = SVDRecommender(n_factors=5, n_epochs=3)
        model.train(sample_ratings)

    def test_predict_returns_float_in_range(self, trained_svd):
        pred = trained_svd.predict(user_id=1, item_id=2)
        assert isinstance(pred, float)
        assert 1.0 <= pred <= 5.0

    def test_recommend_returns_list(self, trained_svd):
        recs = trained_svd.recommend(user_id=1, n=2)
        assert isinstance(recs, list)
        assert len(recs) <= 2

    def test_recommend_excludes_seen_items(self, trained_svd, sample_ratings):
        user_id = 1
        seen = set(
            sample_ratings[sample_ratings["user_id"] == user_id]["item_id"]
        )
        recs = trained_svd.recommend(user_id=user_id, n=10)
        recommended_items = {r[0] for r in recs}
        assert recommended_items.isdisjoint(seen)

    def test_recommend_sorted_desc(self, trained_svd):
        recs = trained_svd.recommend(user_id=3, n=5)
        ratings = [r[1] for r in recs]
        assert ratings == sorted(ratings, reverse=True)

    def test_untrained_model_raises(self):
        model = SVDRecommender()
        with pytest.raises(RuntimeError, match="no ha sido entrenado"):
            model.predict(user_id=1, item_id=1)

    def test_get_user_factors_shape(self, trained_svd):
        factors = trained_svd.get_user_factors(user_id=1)
        assert factors.shape == (10,)  # n_factors = 10

    def test_reproducibility(self, sample_ratings):
        m1 = SVDRecommender(n_factors=5, n_epochs=3, random_state=0)
        m2 = SVDRecommender(n_factors=5, n_epochs=3, random_state=0)
        m1.train(sample_ratings)
        m2.train(sample_ratings)
        assert m1.predict(1, 3) == m2.predict(1, 3)
