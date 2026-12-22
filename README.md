<<<<<<< HEAD
# TicketSense

An LLM order desk for Kartly, a made-up Indian online shop. It reads a customer's message, works out what they want,
looks up the order with tools, and checks every reply against the order records before sending it. Anything it cannot
verify goes to a person.

`ReferenceNotebookForProject.ipynb` is the graded capstone notebook. `main.py` and `ui.py` are the same order desk as a
live app.

## How it works

1. **Label** the message: one of 12 order-desk intents, or OTHER.
2. **Resolve** it: the agent looks up the order and follows the shop's policy (share status, cancel, offer a return,
   start a refund, or ask for the order id).
3. **Verify** the reply: every order id, date, amount and tracking id must come from a tool result, and the action must
   be allowed by the policy.
4. **Hand over** to a person if a check fails, the model is unsure, or the API is down.

The live app also places orders and answers questions about the refund policy.

## Run it

You need [uv](https://docs.astral.sh/uv/) and a free [Groq API key](https://console.groq.com/keys). uv installs the right
Python version by itself.

Create a file named `.env` in this folder (Git ignores it):

```
GROQ_API_KEY=your-key
TS_CACHE_DIR=.cache
```

Start the API, then the page in a second terminal:

```
uv run --env-file .env fastapi dev main.py
uv run streamlit run ui.py
```

- Page: http://localhost:8501
- API docs: http://127.0.0.1:8000/docs

Run the notebook and save its results:

```
uv run --env-file .env jupyter execute --inplace ReferenceNotebookForProject.ipynb
```

Groq's free plan limits how many requests each model gets per day. When the live app runs out, it sends every message to
a person. The notebook keeps its answers in `.cache`, so a second run costs nothing.

## API

| Route | What it does |
|---|---|
| `POST /tickets` | Takes `{"ticket_id": "T-1", "text": "Where is my order KRT-747592?"}` and returns the intent, action, reply and whether a person is needed |
| `GET /orders` | Every order as it stands now |
| `GET /healthz` | `{"status": "ok"}` |

There is no login: the orders are mock data. Orders placed, cancelled or refunded in the app are kept in memory, so a
restart brings back the original records.

## Order data

`orders.json` holds 148 mock orders by order id. The customer ids, item ids, street addresses and pincodes are made up,
and are never sent to the model.

| Field | In `orders.json` |
|---|---|
| Order_Id | the key, such as `KRT-747592` |
| Order_Status, Order_Cost | `status`, `amount_inr` |
| Customer_ID, Customer_Name | `customer_id`, `customer` |
| Delivery_Address, Delivery_Pincode | `address` and `city`, `pincode` |
| Item_ID, Item_Description | `item_id`, `item` |
| Refund_Status | `refund.status`, or `refund` is `null` when there is none |

## Files

| File | What it is |
|---|---|
| `ReferenceNotebookForProject.ipynb` | The graded notebook |
| `main.py` | The API |
| `ui.py`, `.streamlit/config.toml` | The page and its theme |
| `orders.json` | The mock orders |
| `pyproject.toml`, `uv.lock` | Dependencies, and the ruff and ty settings |
=======
# ticketsense
>>>>>>> 1ce44c5f68fe5babc29d3693b371d2af7ab086e0
