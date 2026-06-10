from fastapi.testclient import TestClient

from agentic_lab.api import app


def test_health_endpoint() -> None:
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_task_endpoint() -> None:
    client = TestClient(app)

    response = client.post("/tasks", json={"task": "Calculate (12 + 8) / 5"})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "completed"
    assert "4.0" in body["final_answer"]
