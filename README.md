# sentiment-analysis-api

Sentiment analysis REST API using a pre-trained DistilBERT transformer model.
Input any text — get back a label (POSITIVE / NEGATIVE) and a confidence score.

## Results

Tested on IMDB review samples:

| Text | Label | Confidence |
|---|---|---|
| "I absolutely loved this film!" | POSITIVE | 99.9% |
| "Terrible experience, never again." | NEGATIVE | 99.9% |
| "It was okay, nothing special." | NEGATIVE | 98.21% |

## Stack

`HuggingFace Transformers` · `DistilBERT` · `FastAPI` · `Docker` · `pytest` · `GitHub Actions`

## Quickstart

```bash
git clone https://github.com/Mahad-tech/sentiment-analysis-api.git
cd sentiment-analysis-api
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload
```

API runs at http://localhost:8000
Interactive docs at http://localhost:8000/docs

## API

| Endpoint | Method | Description |
|---|---|---|
| POST /predict | POST | Returns sentiment label + confidence score |
| GET /health | GET | Health check |
| GET /docs | GET | Interactive Swagger UI |

**Example:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I absolutely loved this product!"}'
```

**Response:**
```json
{
  "label": "POSITIVE",
  "score": 0.9998
}
```

## Docker

```bash
docker build -t sentiment-api .
docker run -p 8000:8000 sentiment-api
```

## Run Tests

```bash
pytest tests/ -v
```

## Design Decisions

- Pre-trained `distilbert-base-uncased-finetuned-sst-2-english` — no training from scratch
- Model loads once at startup, not on every request — keeps response time fast
- Empty input returns 422 immediately — no wasted inference
- Mocked model in tests — CI runs fast without downloading weights
