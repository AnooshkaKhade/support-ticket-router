"""Banking ticket classification with a persistent human-review queue."""

import hmac
from pathlib import Path
from uuid import uuid4

import joblib
import streamlit as st
from sentence_transformers import SentenceTransformer

from review_store import complete_review, list_tickets, save_ticket


MODEL_PATH = Path(__file__).resolve().parent / "models/ticket_router.joblib"


@st.cache_resource
def load_router():
    package = joblib.load(MODEL_PATH)
    encoder = SentenceTransformer(package["embedding_model"], device="cpu")
    return package, encoder


def show_classifier():
    with st.form("ticket_form"):
        message = st.text_area(
            "Customer message",
            placeholder="What do I need to do for a refund?",
            height=120,
            max_chars=2000,
        )
        submitted = st.form_submit_button("Analyse message")

    if submitted:
        st.session_state.pop("prediction", None)
        message = " ".join(message.split())

        if not message:
            st.warning("Enter a customer message first.")
            return

        with st.spinner("Analysing the message..."):
            package, encoder = load_router()
            tokens = encoder.tokenizer(
                message,
                truncation=False,
                add_special_tokens=True,
            )["input_ids"]

            if len(tokens) > encoder.max_seq_length:
                st.warning(
                    "Please shorten the message to fit the model's input limit."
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

            st.session_state["prediction"] = {
                "id": str(uuid4()),
                "message": message,
                "predicted_intent": str(classifier.classes_[best_index]),
                "confidence": float(probabilities[best_index]),
                "routing_threshold": float(package["routing_threshold"]),
                "model_version": "minilm-logreg-v1",
                "top_categories": [
                    {
                        "Category": str(classifier.classes_[index]),
                        "Score": f"{probabilities[index]:.1%}",
                    }
                    for index in top_indices
                ],
                "saved": False,
            }

    result = st.session_state.get("prediction")
    if result is None:
        return

    st.subheader("Prediction")
    st.text(result["message"])
    st.write(result["predicted_intent"].replace("_", " ").capitalize())
    st.metric("Model confidence score", f"{result['confidence']:.1%}")

    needs_review = result["confidence"] < result["routing_threshold"]

    if needs_review:
        st.warning("Recommended handling · Human review")
    else:
        st.success("Recommended handling · Automatic routing")

    st.caption(
        f"Automatic-routing threshold: {result['routing_threshold']:.0%}. "
        "Confidence scores can be wrong, including for unrelated messages. "
        "Automatic routing is simulated."
    )

    st.subheader("Top three categories")
    st.table(result["top_categories"])

    if needs_review:
        st.write(
            "Submit this fictional example for review. "
            "Its message and prediction will be stored in the review database."
        )

        if st.button("Submit for review", disabled=result["saved"]):
            ticket = {
                field: result[field]
                for field in (
                    "id",
                    "message",
                    "predicted_intent",
                    "confidence",
                    "routing_threshold",
                    "model_version",
                )
            }

            try:
                save_ticket(ticket)
            except RuntimeError as error:
                st.error(str(error))
                st.caption(
                    "You can retry this submission using the same ticket ID."
                )
            else:
                result["saved"] = True
                st.session_state["prediction"] = result
                st.rerun()

        if result["saved"]:
            st.success("Saved to the review queue.")
            st.caption(f"Ticket reference: {result['id']}")


def reviewer_signed_in():
    if st.session_state.get("reviewer_authenticated", False):
        return True

    with st.form("reviewer_login"):
        password = st.text_input("Reviewer password", type="password")
        submitted = st.form_submit_button("Sign in")

    if submitted:
        try:
            expected_password = st.secrets["REVIEWER_PASSWORD"]
        except (KeyError, FileNotFoundError):
            st.error("Set REVIEWER_PASSWORD in Streamlit Secrets.")
            return False

        if expected_password and hmac.compare_digest(
            password.encode("utf-8"),
            expected_password.encode("utf-8"),
        ):
            st.session_state["reviewer_authenticated"] = True
            st.rerun()
        else:
            st.error("Incorrect reviewer password.")

    return False


def show_review_queue():
    if not reviewer_signed_in():
        return

    if st.button("Sign out"):
        st.session_state["reviewer_authenticated"] = False
        st.rerun()

    st.button("Refresh queue")

    notice = st.session_state.pop("review_notice", None)
    if notice:
        st.info(notice)

    pending_tab, completed_tab = st.tabs(["Pending", "Completed"])

    with pending_tab:
        try:
            tickets = list_tickets()
        except RuntimeError as error:
            st.error(str(error))
            tickets = None

        if tickets == []:
            st.info("The review queue is empty.")

        if tickets:
            st.caption("Showing up to 50 pending tickets, oldest first.")
            by_id = {ticket["id"]: ticket for ticket in tickets}

            selected_id = st.selectbox(
                "Ticket",
                options=list(by_id),
                format_func=lambda value: (
                    f"{by_id[value]['message'][:70]} · {value[:8]}"
                ),
            )

            ticket = by_id[selected_id]
            st.text(ticket["message"])
            st.write("Predicted category", ticket["predicted_intent"])
            st.write("Confidence", f"{ticket['confidence']:.1%}")

            package, _ = load_router()
            categories = package["classifier"].classes_.tolist()
            categories.append("out_of_scope")
            default_index = categories.index(ticket["predicted_intent"])

            with st.form(f"review_{selected_id}"):
                final_intent = st.selectbox(
                    "Final category",
                    options=categories,
                    index=default_index,
                    key=f"final_{selected_id}",
                )

                st.caption(
                    "Keep the predicted category to approve it, or select a "
                    "correction. Use out_of_scope for unrelated messages."
                )
                submitted = st.form_submit_button("Save decision")

            if submitted:
                try:
                    updated = complete_review(
                        selected_id,
                        ticket["predicted_intent"],
                        final_intent,
                    )
                except RuntimeError as error:
                    st.error(str(error))
                else:
                    notice = "Review saved."
                    if not updated:
                        notice = (
                            "This ticket was already reviewed. "
                            "Check Completed."
                        )

                    st.session_state["review_notice"] = notice
                    st.rerun()

    with completed_tab:
        try:
            reviewed = list_tickets(reviewed=True)
        except RuntimeError as error:
            st.error(str(error))
            return

        if not reviewed:
            st.info("Completed reviews will appear here.")
            return

        st.caption(
            "Showing up to 50 completed reviews, most recent first."
        )
        st.dataframe(
            [
                {
                    "Message": ticket["message"],
                    "Predicted": ticket["predicted_intent"],
                    "Final": ticket["final_intent"],
                    "Decision": ticket["status"],
                    "Reviewed": ticket["reviewed_at"],
                }
                for ticket in reviewed
            ],
            hide_index=True,
        )


def main():
    st.set_page_config(
        page_title="Support Ticket Router",
        page_icon="💬",
    )
    st.title("Support Ticket Router")
    st.caption("Banking support demo. Use fictional customer messages.")

    if not MODEL_PATH.exists():
        st.error("Saved model missing. Run save_model.py first.")
        st.stop()

    page = st.radio(
        "Choose a view",
        ["Classify message", "Review queue"],
        horizontal=True,
    )

    if page == "Classify message":
        show_classifier()
    else:
        show_review_queue()


if __name__ == "__main__":
    main()
    