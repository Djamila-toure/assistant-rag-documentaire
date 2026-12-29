from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import HybridIndex, answer, app, load_chunks

# Jeu d'évaluation : question -> section attendue en première position
CASES = [
    ("Combien de jours de congés payés par an ?", "Congés"),
    ("Le télétravail est-il autorisé ?", "Télétravail"),
    ("Sous quel délai les notes de frais sont-elles remboursées ?", "Notes de frais"),
    ("Quelle longueur pour le mot de passe ?", "Sécurité informatique"),
]


@pytest.fixture(autouse=True)
def demo_mode(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)


@pytest.fixture
def index():
    return HybridIndex(load_chunks(Path(__file__).parent / "docs"))


@pytest.mark.parametrize("question,title", CASES)
def test_retrieval(index, question, title):
    assert index.search(question)[0]["title"] == title


def test_refuses_without_evidence(index):
    assert answer(index, "Quelle est la capitale du Japon ?")["sources"] == []


def test_api():
    response = TestClient(app).post("/ask", json={"question": "Combien de jours de congés ?"})
    assert response.status_code == 200
    assert "25 jours" in response.json()["answer"]
