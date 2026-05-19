from transformers import pipeline

def load_model():
    """Load pre-trained DistilBERT sentiment model from HuggingFace."""
    classifier = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        truncation=True,
        max_length=512
    )
    return classifier

def predict(classifier, text: str) -> dict:
    """Run sentiment prediction on a single text string."""
    result = classifier(text)[0]
    return {
        "label": result["label"],
        "score": round(result["score"], 4)
    }
