"""Train and validate a baseline classifier for BANKING77 ticket intents."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


TRAIN_URL = (
    "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
    "master/banking_data/train.csv"
)


def load_cases(path):
    if not path.exists():
        print("Downloading the BANKING77 training split...", flush=True)
        with urlopen(TRAIN_URL, timeout=30) as response:
            data = response.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    by_text = {}
    conflicting_texts = set()

    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            message = " ".join(row["text"].split())
            key = message.casefold()
            label = row["category"].strip()

            if key in by_text and by_text[key][1] != label:
                conflicting_texts.add(key)

            by_text.setdefault(key, (message, label))

    return [
        case
        for key, case in by_text.items()
        if key not in conflicting_texts
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/banking77_train.csv"),
    )
    parser.add_argument(
        "--errors",
        type=Path,
        default=Path("validation_errors.csv"),
    )
    args = parser.parse_args()

    # Split the data into training and validation examples.
    messages, labels = zip(*load_cases(args.data))
    train_text, val_text, train_labels, val_labels = train_test_split(
        messages,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    print(
        f"Training: {len(train_text):,} | "
        f"Validation: {len(val_text):,} | "
        f"Intents: {len(set(labels))}"
    )

    # Compare against always choosing the most common training label.
    most_common_label = Counter(train_labels).most_common(1)[0][0]
    baseline_predictions = [most_common_label] * len(val_labels)

    print(
        "Always predict the most frequent intent: "
        f"accuracy {accuracy_score(val_labels, baseline_predictions):.1%}, "
        f"macro F1 "
        f"{f1_score(val_labels, baseline_predictions, average='macro'):.3f}"
    )

    # Train the text classifier.
    model = make_pipeline(
        TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
        ),
        LogisticRegression(max_iter=1000),
    )
    model.fit(train_text, train_labels)

    predictions = model.predict(val_text)
    validation_probabilities = model.predict_proba(val_text)
    confidence_scores = validation_probabilities.max(axis=1)
    correct = predictions == val_labels

    print(
        "\nTF-IDF + logistic regression: "
        f"accuracy {accuracy_score(val_labels, predictions):.1%}, "
        f"macro F1 {f1_score(val_labels, predictions, average='macro'):.3f}"
    )

    # Inspect the refund example.
    message = "What do I need to do for a refund?"
    probabilities = model.predict_proba([message])[0]

    print("\nRefund example:", message)
    print("Refund prediction:", model.predict([message])[0])
    print("Confidence score:", round(probabilities.max(), 3))
    print("Top three predictions:")

    top_indices = probabilities.argsort()[-3:][::-1]
    for index in top_indices:
        print(model.classes_[index], round(probabilities[index], 3))

    # Evaluate automatic routing at the exploratory 0.5 threshold.
    auto_route = confidence_scores >= 0.5

    print("\nMessages scoring at least 0.5:", auto_route.sum())
    if auto_route.any():
        print(
            "Auto-routed accuracy:",
            f"{correct[auto_route].mean():.1%}",
        )
        print("Auto-routed mistakes:", (~correct[auto_route]).sum())

    # Display incorrect predictions that passed that threshold.
    print("\nWrong predictions scoring at least 0.5:")
    for index in range(len(val_text)):
        if auto_route[index] and not correct[index]:
            print("Message:", val_text[index])
            print("Expected:", val_labels[index])
            print("Predicted:", predictions[index])
            print("Score:", round(confidence_scores[index], 3))
            print()

    # Compare how much work each threshold sends for review.
    print("Threshold | Auto-routed | Accuracy | Mistakes")
    for threshold in [0.2, 0.3, 0.4, 0.5, 0.6]:
        selected = confidence_scores >= threshold
        count = selected.sum()

        if count > 0:
            accuracy = correct[selected].mean()
            mistake_count = (~correct[selected]).sum()
            print(
                f"{threshold:.1f} | {count} | "
                f"{accuracy:.1%} | {mistake_count}"
            )

    # Summarise and export all validation mistakes.
    mistakes = [
        (message, expected, predicted)
        for message, expected, predicted in zip(
            val_text, val_labels, predictions
        )
        if expected != predicted
    ]

    confusions = Counter(
        (expected, predicted)
        for _, expected, predicted in mistakes
    )

    print("\nMost frequent mistakes (expected -> predicted):")
    for (expected, predicted), count in confusions.most_common(5):
        print(f"  {expected} -> {predicted}: {count}")

    args.errors.parent.mkdir(parents=True, exist_ok=True)
    with args.errors.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(
            ["message", "expected_intent", "predicted_intent"]
        )
        writer.writerows(mistakes)

    print(f"\nWrote {len(mistakes):,} validation errors to {args.errors}")


if __name__ == "__main__":
    main()
    