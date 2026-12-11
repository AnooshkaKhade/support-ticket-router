"""Evaluate sentence embeddings for BANKING77 ticket routing."""

import csv
from pathlib import Path

from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from train_baseline import load_cases


def main():
    # Reuse the baseline's data cleaning and exact split.
    messages, labels = zip(
        *load_cases(Path("data/banking77_train.csv"))
    )

    train_text, val_text, train_labels, val_labels = train_test_split(
        messages,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    print(
        f"Training: {len(train_text):,} | "
        f"Validation: {len(val_text):,}"
    )

    # Load a pretrained encoder and keep its weights fixed.
    print("\nLoading the embedding model...", flush=True)
    encoder = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        device="cpu",
    )

    print("\nCreating training embeddings...", flush=True)
    train_embeddings = encoder.encode(
        list(train_text),
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    print("\nCreating validation embeddings...", flush=True)
    val_embeddings = encoder.encode(
        list(val_text),
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    # Train the classifier using training labels only.
    print("\nTraining logistic regression...", flush=True)
    classifier = LogisticRegression(max_iter=1000)
    classifier.fit(train_embeddings, train_labels)

    predictions = classifier.predict(val_embeddings)
    probabilities = classifier.predict_proba(val_embeddings)
    confidence_scores = probabilities.max(axis=1)
    correct = predictions == val_labels

    print(
        "\nEmbedding model accuracy:",
        f"{accuracy_score(val_labels, predictions):.1%}",
    )
    print(
        "Embedding model macro F1:",
        f"{f1_score(val_labels, predictions, average='macro'):.3f}",
    )

    # Compare routing thresholds on validation data.
    print("\nThreshold | Auto-routed | Accuracy | Mistakes")
    for threshold in [0.2, 0.3, 0.4, 0.5, 0.6]:
        selected = confidence_scores >= threshold
        count = selected.sum()

        if count > 0:
            accuracy = correct[selected].mean()
            mistakes = (~correct[selected]).sum()
            print(
                f"{threshold:.1f} | {count} | "
                f"{accuracy:.1%} | {mistakes}"
            )

    # Export mistakes for later inspection.
    output_path = Path("embedding_validation_errors.csv")
    with output_path.open(
        "w", encoding="utf-8", newline=""
    ) as destination:
        writer = csv.writer(destination)
        writer.writerow(
            [
                "message",
                "expected_intent",
                "predicted_intent",
                "confidence",
            ]
        )

        for index, message in enumerate(val_text):
            if not correct[index]:
                writer.writerow(
                    [
                        message,
                        val_labels[index],
                        predictions[index],
                        round(float(confidence_scores[index]), 4),
                    ]
                )

    print(f"\nSaved mistakes to {output_path}")


if __name__ == "__main__":
    main()
    