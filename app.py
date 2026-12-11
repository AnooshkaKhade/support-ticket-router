"""Interactive demo of the evaluated banking ticket classifier."""

from pathlib import Path

import joblib
import streamlit as st
from sentence_transformers import SentenceTransformer


MODEL_PATH = (
    Path(__file__).resolve().parent / "models" / "ticket_router.joblib"
)


@st.cache_resource
def load_router():
    package = joblib.load(MODEL_PATH)
    encoder = SentenceTransformer(
        package["embedding_model"],
        device="cpu",
    )
    return package, encoder


def main():
    st.set_page_config(
        page_title="Support Ticket Router",
        page_icon="💬",
    )

    st.title("Support Ticket Router")
    st.write(
        "Enter a banking support message to predict its category "
        "and see whether it meets the automatic-routing threshold."
    )
    st.caption(
        "Portfolio demo. Routing decisions are simulated. "
        "The model was evaluated on 77 banking categories."
    )

    if not MODEL_PATH.exists():
        st.error("Saved model missing. Run save_model.py first.")
        st.stop()

    with st.form("ticket_form"):
        message = st.text_area(
            "Customer message",
            placeholder="I lost my card. What should I do?",
            height=120,
            max_chars=2000,
        )
        submitted = st.form_submit_button("Analyse message")

    if not submitted:
        return

    message = " ".join(message.split())
    if not message:
        st.warning("Enter a customer message first.")
        return

    with st.spinner("Analysing the message..."):
        package, encoder = load_router()

        # Avoid silently cutting off messages beyond the encoder limit.
        tokens = encoder.tokenizer(
            message,
            truncation=False,
            add_special_tokens=True,
        )["input_ids"]

        if len(tokens) > encoder.max_seq_length:
            st.warning(
                "This message exceeds the model's input limit. "
                "Please shorten it and try again."
            )
            return

        embeddings = encoder.encode(
            [message],
            normalize_embeddings=package["normalize_embeddings"],
            show_progress_bar=False,
        )

        classifier = package["classifier"]
        probabilities = classifier.predict_proba(embeddings)[0]
        top_indices = probabilities.argsort()[-3:][::-1]

        best_index = top_indices[0]
        predicted_intent = classifier.classes_[best_index]
        confidence = float(probabilities[best_index])
        threshold = package["routing_threshold"]

    st.subheader("Prediction")
    st.write(predicted_intent.replace("_", " ").capitalize())
    st.metric("Model confidence score", f"{confidence:.1%}")

    if confidence >= threshold:
        st.success("Recommended handling · Automatic routing")
    else:
        st.warning("Recommended handling · Human review")

    st.caption(
        f"Automatic-routing threshold: {threshold:.0%}. "
        "Confidence scores can be wrong, including for messages "
        "outside the banking categories."
    )

    st.subheader("Top three categories")
    st.table(
        [
            {
                "Category": classifier.classes_[index],
                "Score": f"{probabilities[index]:.1%}",
            }
            for index in top_indices
        ]
    )


if __name__ == "__main__":
    main()