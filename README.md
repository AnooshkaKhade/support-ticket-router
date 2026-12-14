# Support Ticket Router
[Try the live demo](https://anooshka-support-ticket-router.streamlit.app/)


A banking support classifier that predicts customer intent and recommends
automatic routing or human review based on a fixed confidence threshold.

The Streamlit demo shows the predicted category, confidence score,
top three categories, and recommended handling.

## Approach

1. Clean duplicate messages and exclude conflicting duplicate labels.
2. Compare TF-IDF features with pretrained MiniLM sentence embeddings.
3. Train logistic regression to classify 77 banking intents.
4. Select a routing threshold using validation results.
5. Evaluate the selected model on the official test split.
6. Compare a local LLM with the classifier on validation messages.

The MiniLM encoder remains fixed. Logistic regression is trained on
the labelled banking examples.

## Validation results

Both classifiers used the same 7,999 training messages and
2,000 validation messages.

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Most frequent training category | 1.9% | <0.001 |
| TF-IDF + logistic regression | 84.5% | 0.843 |
| MiniLM embeddings + logistic regression | 90.5% | 0.907 |

At a confidence threshold of 0.6, the embedding classifier automatically
accepted 1,173 validation messages, with 8 incorrect predictions.

## Test results

The embedding classifier and 0.6 threshold were selected before
evaluating the official test split.

Seven test messages matched development messages after normalising
case and whitespace. These were excluded.

| Metric | Result |
|---|---:|
| Evaluated test messages | 3,073 |
| Overall accuracy | 90.1% |
| Macro F1 | 0.901 |
| Automatically routed | 1,773 |
| Sent for human review | 1,300 |
| Automatic-routing coverage | 57.7% |
| Accuracy among automatic routes | 99.2% |
| Wrong automatic routes | 14 |

These benchmark figures measure agreement with the dataset labels.

## Human-review workflow

Low-confidence messages can be submitted to a persistent Supabase
PostgreSQL queue.

A password-protected reviewer screen supports:
- Approving the predicted category.
- Correcting the category.
- Marking unrelated messages as out_of_scope.
- Viewing completed decisions and review timestamps.

Submission, approval, correction, sign-out, and persistence after
refresh were manually checked using fictional messages.


## LLM fallback experiment

Llama 3.2 3B received the message and all 77 category names,
with its output constrained to a category in JSON.

In an initial trial on 10 validation messages, the embedding
classifier matched 10 labels and Llama matched 6.

A separate trial randomly sampled 30 validation messages with
embedding confidence scores below 0.6.

| Outcome | Count |
|---|---:|
| Embedding predictions correct | 21/30 |
| Llama predictions correct | 5/30 |
| Classifier errors fixed by Llama | 2 |
| Correct classifier predictions made wrong by Llama | 18 |
| Llama request failures | 0 |

Human review was retained because this LLM configuration introduced
more errors than it corrected.

These small trials describe the tested model and prompt.
They do not establish performance for other LLM configurations.

## Run locally

Use Python 3.12. From the project folder on Windows, run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe save_model.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The first run needs internet access to download the dataset and
pretrained embedding model. Later runs reuse local downloads.

## Reproduce the evaluations

```powershell
.\.venv\Scripts\python.exe train_baseline.py
.\.venv\Scripts\python.exe train_embeddings.py
.\.venv\Scripts\python.exe evaluate_test.py
```

The evaluation scripts export predictions or errors as CSV files.
Keep model and threshold decisions based on validation data when
extending the project.

For the LLM experiments, install Ollama, download `llama3.2:3b`,
and run the local Ollama service. After saving the classifier, run:

```powershell
.\.venv\Scripts\python.exe compare_llm.py
.\.venv\Scripts\python.exe evaluate_fallback.py
```

## Error analysis and limitations

- Short messages can lack enough context to distinguish related intents.
- Some inspected dataset labels appear inconsistent with the wording.
- Confidence scores can be high for incorrect predictions.
- The classifier always selects a banking category, including for
  unrelated messages. Broader out-of-domain evaluation remains pending.
- The benchmark does not measure performance on a live support operation.

Detailed observations are recorded in `error_analysis.md`.

## Data and attribution

This personal project uses BANKING77 by Casanueva et al.,
published with *Efficient Intent Detection with Dual Sentence Encoders*.
The dataset is distributed under CC BY 4.0.

[Dataset source](https://github.com/PolyAI-LDN/task-specific-datasets)
· [Dataset card and licence](https://huggingface.co/datasets/PolyAI/banking77)
· [Research paper](https://arxiv.org/abs/2003.04807)

The sentence encoder is
[sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).