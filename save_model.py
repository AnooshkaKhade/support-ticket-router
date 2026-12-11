"""Train and save the evaluated ticket-routing classifier."""

from pathlib import Path

import joblib
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from train_baseline import load_cases


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
ROUTING_THRESHOLD = 0.6


def main():
    # Use the same data cleaning and training split as our evaluation.
    messages, labels = zip(
        *load_cases(Path("data/banking77_train.csv"))
    )

    train_text, _, train_labels, _ = train_test_split(
        messages,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    print("Loading the embedding model...", flush=True)
    encoder = SentenceTransformer(
        EMBEDDING_MODEL,
        device="cpu",
    )

    print("\nCreating training embeddings...", flush=True)
    train_embeddings = encoder.encode(
        list(train_text),
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    print("\nTraining the classifier...", flush=True)
    classifier = LogisticRegression(max_iter=1000)
    classifier.fit(train_embeddings, train_labels)

    # Keep the classifier and its required settings together.
    model_package = {
        "classifier": classifier,
        "embedding_model": EMBEDDING_MODEL,
        "normalize_embeddings": True,
        "routing_threshold": ROUTING_THRESHOLD,
        "training_examples": len(train_text),
    }

    output_path = Path("models/ticket_router.joblib")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_package, output_path)

    print(f"\nSaved classifier to: {output_path}")
    print("Training examples:", len(train_text))
    print("Routing threshold:", ROUTING_THRESHOLD)


if __name__ == "__main__":
    main()