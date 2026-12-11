"""Evaluate the selected embedding classifier on unseen test messages."""

import csv
from pathlib import Path
from urllib.request import urlopen

from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from train_baseline import load_cases


TEST_URL = (
    "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
    "master/banking_data/test.csv"
)

THRESHOLD = 0.6


def main():
    # Recreate the same training split used during validation.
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

    # Download the official test file.
    test_path = Path("data/banking77_test.csv")
    if not test_path.exists():
        print("Downloading the official test data...", flush=True)
        with urlopen(TEST_URL, timeout=30) as response:
            data = response.read()
        test_path.parent.mkdir(parents=True, exist_ok=True)
        test_path.write_bytes(data)

    with test_path.open(encoding="utf-8-sig", newline="") as source:
        test_rows = list(csv.DictReader(source))

    # Exclude exact matches to development messages after normalisation.
    development_messages = {
        message.casefold() for message in messages
    }
    test_cases = []
    overlap_count = 0

    for row in test_rows:
        message = " ".join(row["text"].split())
        if message.casefold() in development_messages:
            overlap_count += 1
        else:
            test_cases.append((message, row["category"].strip()))

    if not test_cases:
        raise ValueError("No test messages remain after overlap checks.")

    test_text, test_labels = zip(*test_cases)

    print("Official test rows:", len(test_rows))
    print("Excluded overlapping rows:", overlap_count)
    print("Test messages evaluated:", len(test_text))
    print("Fixed routing threshold:", THRESHOLD)

    # Use the same pretrained encoder and classifier settings.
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

    print("\nTraining the classifier...", flush=True)
    classifier = LogisticRegression(max_iter=1000)
    classifier.fit(train_embeddings, train_labels)

    print("\nCreating test embeddings...", flush=True)
    test_embeddings = encoder.encode(
        list(test_text),
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    predictions = classifier.predict(test_embeddings)
    probabilities = classifier.predict_proba(test_embeddings)
    confidence_scores = probabilities.max(axis=1)

    correct = predictions == test_labels
    auto_route = confidence_scores >= THRESHOLD

    print("\nTEST RESULTS")
    print("Accuracy:", f"{accuracy_score(test_labels, predictions):.1%}")
    print(
        "Macro F1:",
        f"{f1_score(test_labels, predictions, average='macro'):.3f}",
    )
    print("Automatically routed:", auto_route.sum())
    print("Sent for review:", (~auto_route).sum())
    print("Automatic-routing coverage:", f"{auto_route.mean():.1%}")

    if auto_route.any():
        print(
            "Automatic-routing accuracy:",
            f"{correct[auto_route].mean():.1%}",
        )
        print(
            "Wrong automatic routes:",
            (~correct[auto_route]).sum(),
        )
    else:
        print("Automatic-routing accuracy: no messages accepted")

    # Save every prediction so the results can be inspected.
    output_path = Path("test_predictions.csv")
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
                "decision",
            ]
        )

        for index, message in enumerate(test_text):
            decision = "human_review"
            if auto_route[index]:
                decision = "auto_route"

            writer.writerow(
                [
                    message,
                    test_labels[index],
                    predictions[index],
                    round(float(confidence_scores[index]), 4),
                    decision,
                ]
            )

    print(f"\nSaved predictions to {output_path}")


if __name__ == "__main__":
    main()
    