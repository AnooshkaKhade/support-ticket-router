"""Store ticket-review records in Supabase."""

import json
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import streamlit as st


def queue_request(method, parameters=None, payload=None, preference=None):
    try:
        project_url = st.secrets["SUPABASE_URL"].strip().rstrip("/")
        secret_key = st.secrets["SUPABASE_SECRET_KEY"].strip()
    except (KeyError, FileNotFoundError):
        raise RuntimeError(
            "Add the Supabase connection details in Streamlit Secrets."
        ) from None

    if not project_url or not secret_key:
        raise RuntimeError("The Supabase connection settings are empty.")

    url = f"{project_url}/rest/v1/review_queue"
    if parameters:
        url += "?" + urlencode(parameters)

    headers = {
        "apikey": secret_key,
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if preference:
        headers["Prefer"] = preference

    body = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")

    request = Request(
        url,
        data=body,
        headers=headers,
        method=method,
    )

    try:
        with urlopen(request, timeout=20) as response:
            content = response.read()
    except HTTPError as error:
        raise RuntimeError(
            f"Database request failed with HTTP {error.code}. "
            "Check the Supabase settings and table permissions."
        ) from None
    except (URLError, TimeoutError):
        raise RuntimeError(
            "The database could not be reached. Please try again."
        ) from None

    if not content:
        return []

    try:
        return json.loads(content)
    except ValueError:
        raise RuntimeError(
            "The database returned an unexpected response."
        ) from None


def save_ticket(ticket):
    """Retrying the same ticket ID will not create a duplicate."""
    queue_request(
        "POST",
        parameters={"on_conflict": "id"},
        payload=ticket,
        preference="resolution=ignore-duplicates,return=minimal",
    )


def list_tickets(reviewed=False):
    """Read up to 50 pending tickets or recent completed reviews."""
    status_filter = "eq.pending"
    ordering = "created_at.asc,id.asc"

    if reviewed:
        status_filter = "neq.pending"
        ordering = "reviewed_at.desc,id.asc"

    return queue_request(
        "GET",
        parameters={
            "select": "*",
            "status": status_filter,
            "order": ordering,
            "limit": 50,
        },
    )


def complete_review(ticket_id, predicted_intent, final_intent):
    """Update a pending ticket without overwriting another review."""
    status = "approved"
    if final_intent != predicted_intent:
        status = "corrected"

    updated_rows = queue_request(
        "PATCH",
        parameters={
            "id": f"eq.{ticket_id}",
            "status": "eq.pending",
        },
        payload={
            "status": status,
            "final_intent": final_intent,
            "reviewed_at": datetime.now(timezone.utc).isoformat(),
        },
        preference="return=representation",
    )

    return bool(updated_rows)
