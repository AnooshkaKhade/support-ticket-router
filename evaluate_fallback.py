"""Compare models on validation messages flagged for human review."""

import csv
import random
from pathlib import Path
from urllib.error import URLError

import joblib
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split

from compare_llm import classify_with_llama
from train_baseline import load_cases


SAMPLE_SIZE = 30


def main():
    messages, labels = zip(
        *load_cases(Path("data/banking77_train.csv"))
    )

    _, val_text, _, val_labels = train_test_split(
        messages,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    package = joblib.load("models/ticket_router.joblib")
    classifier = package["classifier"]
    threshold = package["routing_threshold"]
    categories = classifier.classes_.tolist()

    print("Loading the embedding model...", flush=True)
    encoder = SentenceTransformer(
        package["embedding_model"],
        device="cpu",
    )

    print("Checking validation confidence scores...", flush=True)
    embeddings = encoder.encode(
        list(val_text),
        normalize_embeddings=package["normalize_embeddings"],
        show_progress_bar=True,
    )

    probabilities = classifier.predict_proba(embeddings)
    confidence_scores = probabilities.max(axis=1)
    predictions = classifier.classes_[probabilities.argmax(axis=1)]

    eligible_indices = [
        index
        for index, score in enumerate(confidence_scores)
        if score < threshold
    ]

    if not eligible_indices:
        print("No validation messages are below the threshold.")
        return

    sample_indices = random.Random(42).sample(
        eligible_indices,
        min(SAMPLE_SIZE, len(eligible_indices)),
    )

    print("Messages below threshold:", len(eligible_indices))
    print("Messages selected:", len(sample_indices))

    embedding_correct = 0
    llama_correct = 0
    fixes = 0
    regressions = 0
    failures = 0

    output_path = Path("validation_fallback_comparison.csv")
    with output_path.open(
        "w", encoding="utf-8", newline=""
    ) as destination:
        writer = csv.writer(destination)
        writer.writerow(
            [
                "message",
                "expected_intent",
                "embedding_prediction",
                "embedding_confidence",
                "llama_prediction",
                "llama_error",
            ]
        )

        for number, index in enumerate(sample_indices, start=1):
            message = val_text[index]
            expected = val_labels[index]
            embedding_prediction = predictions[index]

            print(
                f"\nMessage {number}/{len(sample_indices)}",
                flush=True,
            )
            print(message, flush=True)
            print("Waiting for Llama...", flush=True)

            llama_prediction = ""
            error = ""

            try:
                llama_prediction = classify_with_llama(
                    message, categories
                )
            except (
                URLError,
                TimeoutError,
                ValueError,
                KeyError,
            ) as exception:
                error = str(exception)
                failures += 1

            embedding_is_correct = embedding_prediction == expected
            llama_is_correct = llama_prediction == expected

            embedding_correct += int(embedding_is_correct)
            llama_correct += int(llama_is_correct)
            fixes += int(
                not embedding_is_correct and llama_is_correct
            )
            regressions += int(
                embedding_is_correct and not llama_is_correct
            )

            print("Expected:", expected)
            print("Embeddings:", embedding_prediction)
            print("Llama:", llama_prediction or "REQUEST FAILED")
            if error:
                print("Error:", error)

            writer.writerow(
                [
                    message,
                    expected,
                    embedding_prediction,
                    round(float(confidence_scores[index]), 4),
                    llama_prediction,
                    error,
                ]
            )
            destination.flush()

    count = len(sample_indices)
    print("\nFALLBACK TRIAL RESULTS")
    print("Messages:", count)
    print("Embeddings correct:", f"{embedding_correct}/{count}")
    print("Llama correct:", f"{llama_correct}/{count}")
    print("Classifier errors fixed by Llama:", fixes)
    print("Previously correct, now wrong or failed:", regressions)
    print("Llama request failures:", failures)
    print(f"Saved comparison to {output_path}")


if __name__ == "__main__":
    main()