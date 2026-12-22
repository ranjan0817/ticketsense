"""TicketSense help desk: a chat with the order desk, and a tab with every order.

Start the API first, then run:  uv run streamlit run ui.py
"""

import os
import uuid
from datetime import date
from typing import Literal

import httpx
import streamlit as st

API_URL = os.environ.get("TICKETSENSE_API", "http://127.0.0.1:8000")
AVATARS = {"user": ":material/person:", "assistant": ":material/support_agent:"}
STATUSES = ["placed", "packed", "shipped", "delivered", "cancelled"]
RESULTS: dict[str, tuple[str, Literal["blue", "orange", "green"]]] = {  # the API's action -> words and colour
    "SHARE_STATUS": ("Status shared", "green"),
    "CANCEL_ORDER": ("Order cancelled", "green"),
    "START_REFUND": ("Refund started", "green"),
    "PLACE_ORDER": ("Order placed", "green"),
    "SHARE_POLICY": ("Policy shared", "green"),
    "OFFER_RETURN": ("Return offered", "blue"),
    "ASK_ORDER_ID": ("Order number needed", "blue"),
    "ASK_ORDER_DETAILS": ("Order details needed", "blue"),
    "ESCALATE": ("Sent to a person", "orange"),
}


def ask(text):
    """Send one message to the API and return the chat entry for its answer."""
    ticket = {"ticket_id": f"UI-{uuid.uuid4().hex[:6]}", "text": text}
    try:
        response = httpx.post(f"{API_URL}/tickets", json=ticket, timeout=120)
        response.raise_for_status()
    except httpx.HTTPError:
        return {"role": "assistant", "text": f"The order desk did not answer. Is the API running at {API_URL}?"}
    answer = response.json()
    return {"role": "assistant", "text": answer["reply"], "intent": answer["intent"], "action": answer["action"]}


def show_message(entry):
    with st.chat_message(entry["role"], avatar=AVATARS[entry["role"]]):
        st.text(entry["text"])  # plain text: a message must never be able to format the page
        if "action" in entry:
            result, color = RESULTS[entry["action"]]
            topic = "Other request" if entry["intent"] == "OTHER" else entry["intent"].replace("_", " ").capitalize()
            with st.container(horizontal=True, gap="small"):
                st.badge(result, color=color)
                st.badge(topic, color="gray")


def show_all_orders():
    try:
        response = httpx.get(f"{API_URL}/orders", timeout=5)
        response.raise_for_status()
    except httpx.HTTPError:
        st.error(f"The orders did not load. Is the API running at {API_URL}?")
        return
    orders = response.json()
    words = st.text_input("Search", placeholder="Order number, customer or item").strip().lower()
    status = st.pills("Status", STATUSES, format_func=str.capitalize)
    rows = [
        {
            "Order": order["order_id"],
            "Customer": order["customer"] or "New order",
            "Item": f"{order['quantity']} × {order['item']}",
            "Total": order["amount_inr"],
            "Status": order["status"].capitalize(),
            "Ordered": date.fromisoformat(order["order_date"]),
            "Refund": order["refund"]["status"].capitalize() if order["refund"] else "None",
        }
        for order in orders
        if (not status or order["status"] == status)
        and words in f"{order['order_id']} {order['customer']} {order['item']}".lower()
    ]
    rows.sort(key=lambda row: row["Ordered"], reverse=True)
    st.caption(f"{len(rows)} of {len(orders)} orders, newest first")
    if rows:
        columns = {
            "Total": st.column_config.NumberColumn(format="₹%d"),
            "Ordered": st.column_config.DateColumn(format="DD MMM YYYY"),
        }
        st.dataframe(rows, hide_index=True, height=520 if len(rows) > 13 else "content", column_config=columns)
    else:
        st.info("No order matches. Try a different word or status.")


st.set_page_config(page_title="TicketSense", page_icon="📦")
chat = st.session_state.setdefault(
    "chat", [{"role": "assistant", "text": "Hello, this is Kartly's order desk. How can I help?"}]
)

st.title("TicketSense", anchor=False)
st.caption("Kartly order desk")
desk_tab, orders_tab = st.tabs(["Help desk", "All orders"], on_change="rerun")
if orders_tab.open:
    with orders_tab:
        show_all_orders()
    st.stop()  # the message box belongs to the help desk only

with desk_tab:
    messages = st.container()
with messages:
    for entry in chat:
        show_message(entry)
if text := (st.chat_input("Type a message, for example: Where is my order KRT-123456?", max_chars=2000) or "").strip():
    chat.append({"role": "user", "text": text})
    with messages:
        show_message(chat[-1])
        with st.spinner("Checking..."):
            chat.append(ask(text))
        show_message(chat[-1])
