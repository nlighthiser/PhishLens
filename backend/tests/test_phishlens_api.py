import pytest

from fastapi.testclient import TestClient

from backend.phishlens_api import app
from ai.inference.domain_validation import verify_domain


TOKEN = "local-test-token-" + "x" * 40

HEADERS = {
    "Authorization": f"Bearer {TOKEN}"
}


@pytest.fixture(scope="module")
def client():
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(
            "PHISHLENS_API_TOKEN",
            TOKEN,
        )

        with TestClient(app) as test_client:
            yield test_client


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "online"

    assert response.json()["models"] == {
        "website": "ready",
        "email": "ready",
        "sms": "ready",
    }


def test_authentication_required(client):
    response = client.post(
        "/v1/analyze",
        json={
            "kind": "website",
            "content": "https://example.com",
        },
    )

    assert response.status_code == 401


def test_invalid_token(client):
    response = client.post(
        "/v1/analyze",
        headers={
            "Authorization": "Bearer invalid"
        },
        json={
            "kind": "website",
            "content": "https://example.com",
        },
    )

    assert response.status_code == 401


@pytest.mark.parametrize(
    "kind,content",
    [
        ("website", "https://example.com"),
        ("email", "Please attend the meeting tomorrow."),
        ("sms", "Verify your account immediately."),
    ],
)
def test_analysis(client, kind, content):
    response = client.post(
        "/v1/analyze",
        headers=HEADERS,
        json={
            "kind": kind,
            "content": content,
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["analysis_type"] == kind
    assert 0 <= result["risk_score"] <= 100
    assert isinstance(result["phishing_flag"], bool)
    assert "notice" in result

    assert response.headers["Cache-Control"] == "no-store"


def test_empty_content(client):
    response = client.post(
        "/v1/analyze",
        headers=HEADERS,
        json={
            "kind": "sms",
            "content": "",
        },
    )

    assert response.status_code == 422


def test_invalid_analysis_type(client):
    response = client.post(
        "/v1/analyze",
        headers=HEADERS,
        json={
            "kind": "invalid",
            "content": "Example",
        },
    )

    assert response.status_code == 422


def test_domain_match():
    result = verify_domain(
        "https://www.example.com",
        "example.com",
    )

    assert result["matches_expected_domain"] is True


def test_deceptive_domain():
    result = verify_domain(
        "https://example.com.example.org",
        "example.com",
    )

    assert result["matches_expected_domain"] is False


def test_invalid_domain():
    with pytest.raises(ValueError):
        verify_domain("127.0.0.1")


def test_domain_endpoint(client):
    response = client.post(
        "/v1/domain",
        headers=HEADERS,
        json={
            "domain": "https://www.example.com",
            "expected_domain": "example.com",
            "lookup_dns": False,
        },
    )

    assert response.status_code == 200
    assert response.json()["matches_expected_domain"]


def test_validation_does_not_echo_content(client):
    response = client.post(
        "/v1/analyze",
        headers=HEADERS,
        json={
            "kind": "invalid",
            "content": "private-test-message",
        },
    )

    assert response.status_code == 422
    assert "private-test-message" not in response.text
