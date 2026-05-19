from fastapi import FastAPI, HTTPException
from src.schemas import SentimentRequest, SentimentResponse
from src.model import load_model, predict
import time

app = FastAPI(
    title="Sentiment Analysis API",
    description="Predict sentiment of text using DistilBERT",
    version="1.0"
)

print("Loading model...")
start = time.time()
classifier = load_model()
print(f"Model loaded in {time.time() - start:.2f}s")

@app.get("/health")
def health():
    return {"status": "ok", "model": "distilbert-base-uncased-finetuned-sst-2-english"}

@app.post("/predict", response_model=SentimentResponse)
def predict_sentiment(request: SentimentRequest):
    if not request.text or not request.text.strip():
        raise HTTPException(status_code=422, detail="Text cannot be empty")
    result = predict(classifier, request.text)
    return SentimentResponse(label=result["label"], score=result["score"])