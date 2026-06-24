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
- **Named entity recognition** — messages are run through spaCy
  (`en_core_web_sm`) to detect entities (numbers, items, etc.); these aren't
  shown to the user but feed the price extraction below.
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


## Usage

```bash
uv run python main.py
```

On first run the model trains on `intents.json` and saves `chatbot_model.pth` +
`dimensions.json`; later runs load the saved model. Type messages at the prompt
and `/quit` to exit.

### Examples

**Small talk** — the message is classified into an intent and one of its
responses is chosen at random:

```
Enter Message: Hello
Good to see you again!
Enter Message: Goodbye
Sad to see you go :(
```

**Questions** — knowledge intents reply with a fixed response:

```
Enter Message: What is coding?
Programing, coding or software development, means writing computer code to automate tasks.
Enter Message: Where can I learn to code?
Check out my blog channel
```

**Price extraction** — spaCy pulls the quantity (`CARDINAL`) and the item noun,
then looks the item up in the price list and prints the total (the `price`
intent itself has no text response):

```
Enter Message: get price of 5 bananas
5 banana x 0.5 = $2.50
Enter Message: How much for 3 apples
3 apple x 0.3 = $0.90
Enter Message: Cost of 4 mangoes
4 mango x 1.2 = $2.40
Enter Message: Price of milk
1 milk x 1.5 = $1.50
```

Items that aren't in the price list are handled gracefully:

```
Enter Message: What is the price of 3 pineapples
Sorry, I don't have a price for that
```

**Live stocks** — the `stocks` intent fetches real quotes via `yfinance`
(values vary with the market):

```
Enter Message: What are my stocks?
Your portfolio:
  AAPL: $297.04
  META: $559.58
  NVDA: $199.12
  GS: $1,081.08
Here are your stocks!
```

**Fuzzy word matching** — words outside the training vocabulary (e.g.
*"software development"* when the model learned *"software developmnent"*) are
embedded and mapped to the closest known word, so the right intent still fires:

```
Enter Message: Tell me about software development
Programing, coding or software development, means writing computer code to automate tasks.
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
