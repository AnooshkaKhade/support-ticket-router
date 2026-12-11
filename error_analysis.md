# Error analysis

## Refund intent confusion
Message: What do I need to do for a refund?
Expected: request_refund
Predicted: Refund_not_showing_up

The model confused requesting a refund with checking on a pending refund.
Some training examples have ambiguous wording, which needs further review.


## Confidence-based routing

Using a confidence threshold of 0.5 on 2,000 validation messages:
- Automatically routed: 581 (29.1%)
- Sent for human review: 1,419 (70.9%)
- Correct automatic predictions: 577
- Incorrect automatic predictions: 4
- Accuracy among automatically routed messages: 99.3%

The threshold is exploratory. We will compare other thresholds
on validation data before evaluating the final choice on the test set.


## Errors above the 0.5 confidence threshold

Four incorrect predictions passed the threshold.

Observed issues:
- Related categories can be difficult to distinguish from vague messages.
- The model sometimes identifies the topic but misses the question,
  such as card availability versus card limits.
- Some expected labels require context absent from the message.

Confidence alone does not catch every error. A wrong prediction
received a score of 0.782.


## Model comparison

Both models used the same training and validation split.

| Model | Validation accuracy | Macro F1 |
|---|---:|---:|
| TF-IDF + logistic regression | 84.5% | 0.843 |
| MiniLM embeddings + logistic regression | 90.5% | 0.907 |

The embedding model improved accuracy by 6 percentage points.

At thresholds giving approximately 99.3% automatic-routing accuracy:
- TF-IDF routed 581 messages, with 4 mistakes.
- Embeddings routed 1,173 messages, with 8 mistakes.

These are validation results. Final test performance remains unmeasured.


## Review of embedding errors above 0.6 confidence

- "Why am I being declined?" lacks enough context to select a category.
- A stolen-card message is labelled lost_or_stolen_phone.
  The model's lost_or_stolen_card prediction matches the wording.
- A declined loan-payment message is labelled top_up_failed.
  This label needs further review.

Keep the original labels for benchmark scoring.
Record suspected label errors separately.
Consider clarification for messages with insufficient context.


## Final test evaluation

Model: pretrained MiniLM sentence embeddings + logistic regression.
Routing threshold: 0.6, selected using validation results.

Of 3,080 official test messages, 7 matched development messages
after normalising case and whitespace. These were excluded.

Results on the remaining 3,073 messages:
- Overall accuracy: 90.1%
- Macro F1: 0.901
- Automatically routed: 1,773 (57.7%)
- Sent for human review: 1,300 (42.3%)
- Accuracy among automatic routes: 99.2%
- Wrong automatic routes: 14

Accuracy measures agreement with dataset labels.
Human review was simulated by flagging messages for review.


## Interactive demo checks

- Refund request: correct category, 50.2% score, human review.
- Lost card: appropriate category, 52.4% score, human review.
- Restaurant recommendation: irrelevant banking category,
  6.9% score, human review.

The classifier always selects a banking category.
The confidence threshold caught this unrelated example,
but broader out-of-domain testing is still needed.


## Initial LLM comparison

On the same 10 validation messages:
- Embedding classifier: 10 correct.
- Llama 3.2 3B: 6 correct.
- Llama request failures: 0.

Llama confused related categories and sometimes inferred details
absent from the message.

This small trial does not establish whether Llama improves routing
for low-confidence classifier predictions. Evaluate that group separately.


## LLM fallback trial

Randomly sampled 30 validation messages with embedding scores below 0.6.

- Embedding classifier correct: 21/30.
- Llama correct: 5/30.
- Classifier errors fixed by Llama: 2.
- Correct classifier predictions made wrong by Llama: 18.
- Request failures: 0.

Decision: retain human review for low-confidence messages.
This LLM configuration introduced more errors than it corrected.
The sample is small, and the finding applies to this configuration.