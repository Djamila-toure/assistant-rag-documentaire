# Assistant RAG documentaire

Répond à des questions sur des documents internes (fictifs) et cite ses sources.

## Fonctionnalités

- Recherche hybride : BM25 et similarité vectorielle, fusionnées par rangs réciproques
- Reranking et refus de répondre sans passage pertinent
- API FastAPI et jeu d'évaluation testé
- Embeddings et génération via une API compatible OpenAI (facultatif)

## Lancer le projet

```bash
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
pytest -q
uvicorn app:app --reload   # puis ouvrir http://localhost:8000/docs
```

## Limites

Sans clé API, les vecteurs sont du TF-IDF local et la réponse est le meilleur passage. Corpus de démonstration très petit.
