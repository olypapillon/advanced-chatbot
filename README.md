# Advanced Chatbot

A small, self-contained chatbot that classifies a user's message into an
*intent* (greeting, goodbye, stocks, price, …) with a PyTorch neural network and
then responds — optionally triggering a Python function for that intent.

It started as a classic bag-of-words intent classifier and was extended with
four modern NLP features: fuzzy word matching with embeddings, named entity
recognition, price extraction, and live stock lookups.

## Features

- **Intent classification** — a feed-forward neural network (PyTorch) trained on
  the patterns in `intents.json`. Messages are encoded as a bag-of-words vector.
- **Similarity search for unknown words** — words the model has never seen are
  embedded with `sentence-transformers` (`all-MiniLM-L6-v2`) and mapped to their
  closest known vocabulary word (cosine similarity above a threshold), so
  synonyms and near-misses still activate the right features.
- **Named entity recognition** — every message is run through spaCy
  (`en_core_web_sm`); detected entities (people, orgs, places, dates, numbers)
  are printed.
- **Price extraction** — for messages like *"get price of 5 bananas"*, spaCy's
  NER pulls the quantity out as a `CARDINAL` entity and its part-of-speech tags
  find the item noun, which is looked up in a small price list to compute a
  total.
- **Live stock prices** — the `stocks` intent fetches real quotes for a
  portfolio of tickers via `yfinance` (Yahoo Finance).

## Project layout

| File | Purpose |
| --- | --- |
| `main.py` | Model, `ChatbotAssistant`, and the four feature functions |
| `intents.json` | Intents: tags, training patterns, and responses |
| `pyproject.toml` | Dependencies (managed with [uv](https://docs.astral.sh/uv/)) |

## Setup

Requires Python 3.12+. Dependencies are managed with `uv`.

```bash
uv sync
uv run python -m spacy download en_core_web_sm
```

> **Note on PyTorch:** `torch` is pinned to `2.2.2` (the last release with macOS
> Intel wheels), so `transformers` and `sentence-transformers` are pinned to
> versions compatible with that — `transformers<5` and `sentence-transformers<3`.

## Usage

```bash
uv run python main.py
```

On first run the model trains on `intents.json` and saves `chatbot_model.pth` +
`dimensions.json`; later runs load the saved model. Type messages at the prompt
and `/quit` to exit.

```
Enter Message: get price of 5 bananas
Entities: [('5', 'CARDINAL')]
  5 x banana = $2.50
Let me work out that price for you.
```

If you change `intents.json` (e.g. add an intent or pattern), delete
`chatbot_model.pth` and `dimensions.json` so the model retrains with the new
vocabulary.

## How it was built

1. Began with a standard bag-of-words intent classifier: tokenize + lemmatize
   patterns with NLTK, build a vocabulary, train a small PyTorch network.
2. Added **embedding-based similarity** so unknown words map to the nearest
   known vocabulary word instead of being ignored.
3. Added **spaCy NER** and surfaced detected entities on every message.
4. Added a **`price` intent** and a `get_price` function. It was first written
   with a regex, then reworked to use the spaCy pipeline — NER for the quantity,
   POS tags for the item noun — so the same model powers both features.
5. Added a **`stocks` intent** wired to `yfinance` for live quotes.
6. Pinned the NLP dependencies to versions compatible with the Intel-Mac
   PyTorch build.
