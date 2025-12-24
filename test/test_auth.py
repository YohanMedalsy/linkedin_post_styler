import pytest
from fastapi.testclient import TestClient
from fastapi import HTTPException
import os
from unittest.mock import patch, MagicMock
from src.main import app
from src.auth import get_api_key


@pytest.fixture
def test_client():
    return TestClient(app)


@pytest.fixture
def mock_api_key():
    with patch.dict(os.environ, {"API_KEY": "test-api-key"}):
        yield


def test_missing_api_key(test_client, mock_api_key):
    """Test that requests without API keys are rejected"""
    response = test_client.post("/api/process-posts")
    assert response.status_code == 403
    assert "API key is missing" in response.text


def test_invalid_api_key(test_client, mock_api_key):
    """Test that requests with invalid API keys are rejected"""
    response = test_client.post(
        "/api/process-posts",
        headers={"X-API-Key": "wrong-api-key"}
    )
    assert response.status_code == 403
    assert "Invalid API key" in response.text


def test_valid_api_key(test_client, mock_api_key):
    """Test that requests with a valid API key are accepted"""
    # Mock the actual pipeline.run function to avoid running the pipeline
    with patch("src.main.pipeline.run", return_value=[]):
        response = test_client.post(
            "/api/process-posts",
            headers={"X-API-Key": "test-api-key"},
            json={
                "advocate_id": "test-advocate",
                "board_id": "test-board",
                "output_posts_limit": 5,
                "posts": []
            }
        )
        assert response.status_code == 200
        assert response.json() == []


def test_health_endpoint_no_auth(test_client):
    """Test that health endpoint is accessible without API key"""
    response = test_client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
