"""
Pruebas de integración para la API de recomendaciones.
Ejecutar con: pytest tests/integration/ -v
"""
import pytest
from httpx import AsyncClient, ASGITransport
from api.main import app


@pytest.mark.asyncio
class TestRecommendationsAPI:

    async def test_health_check(self):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

    async def test_get_recommendations_svd(self):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get(
                "/recommend/1", params={"algo": "svd", "n": 5}
            )
        assert response.status_code == 200
        data = response.json()
        assert data["user_id"] == 1
        assert data["algorithm"] == "svd"
        assert len(data["recommendations"]) == 5
        for rec in data["recommendations"]:
            assert 1.0 <= rec["predicted_rating"] <= 5.0

    async def test_get_recommendations_knn(self):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get(
                "/recommend/1", params={"algo": "knn", "variant": "user", "n": 5}
            )
        assert response.status_code == 200
        data = response.json()
        assert data["algorithm"] == "knn"
        assert len(data["recommendations"]) <= 5

    async def test_invalid_user_returns_404(self):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get(
                "/recommend/99999", params={"algo": "svd"}
            )
        assert response.status_code == 404

    async def test_n_out_of_range_returns_422(self):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get(
                "/recommend/1", params={"algo": "svd", "n": 999}
            )
        assert response.status_code == 422

    async def test_metrics_endpoint(self):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/metrics", params={"algo": "svd"})
        assert response.status_code == 200

    async def test_comparison_endpoint(self):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/metrics/compare")
        assert response.status_code == 200
