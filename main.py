import os
import re
import json
import random
import nltk
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Heavy libraries for the new features. They are imported lazily (only when
# first needed) so the program still starts quickly.
import spacy
import yfinance as yf
from sentence_transformers import SentenceTransformer, util

SIMILARITY_THRESHOLD = 0.70

PRICE_LIST = {
    "banana": 0.50,
    "apple": 0.30,
    "orange": 0.40,
    "mango": 1.20,
    "egg": 0.25,
    "milk": 1.50,
    "bread": 2.00,
}


class ChatbotModel(nn.Module):
    def __init__(self, input_size, output_size):
        super(ChatbotModel, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, output_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)

        return x


class ChatbotAssistant:
    def __init__(self, intents_path, function_mappings=None):
        self.model = None
        self.intents_path = intents_path

        self.documents = []
        self.vocabulary = []
        self.intents = []
        self.intents_responses = {}

        self.function_mappings = function_mappings
        self.X: np.ndarray
        self.y: np.ndarray

        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self.vocab_embeddings = None
        self.entity = spacy.load("en_core_web_sm")

    @staticmethod
    def tokenize_and_lemmatize(text):
        lemmatizer = nltk.WordNetLemmatizer()

        words = nltk.word_tokenize(text)
        words = [lemmatizer.lemmatize(word.lower()) for word in words]

        return words

    def closest_known_word(self, word):
        word_vec = self.embedder.encode(word, convert_to_tensor=True)
        scores = util.cos_sim(word_vec, self.vocab_embeddings)[0]
        best_index = int(torch.argmax(scores))
        if float(scores[best_index]) >= SIMILARITY_THRESHOLD:
            return self.vocabulary[best_index]
        return None

    def bag_of_words(self, words):
        known = set(words)
        for word in words:
            if word not in self.vocabulary:
                match = self.closest_known_word(word)
                if match is not None:
                    known.add(match)
        return [1 if word in known else 0 for word in self.vocabulary]

    def extract_entities(self, text):
        doc = self.entity(text)
        return [(ent.text, ent.label_) for ent in doc.ents]

    def build_vocab_embeddings(self):
        self.vocab_embeddings = self.embedder.encode(
            self.vocabulary, convert_to_tensor=True
        )

    def parse_intents(self):

        if os.path.exists(self.intents_path):
            with open(self.intents_path, "r") as f:
                intents_data = json.load(f)

            for intent in intents_data["intents"]:
                if intent["tag"] not in self.intents:
                    self.intents.append(intent["tag"])
                    self.intents_responses[intent["tag"]] = intent["responses"]

                for pattern in intent["patterns"]:
                    pattern_words = self.tokenize_and_lemmatize(pattern)
                    self.vocabulary.extend(pattern_words)
                    self.documents.append((pattern_words, intent["tag"]))

                self.vocabulary = sorted(set(self.vocabulary))

            if self.vocabulary:
                self.build_vocab_embeddings()

    def prepare_data(self):
        bags = []
        indices = []

        for words, tag in self.documents:
            bag = self.bag_of_words(words)
            intent_index = self.intents.index(tag)
            bags.append(bag)
            indices.append(intent_index)

        self.X = np.array(bags)
        self.y = np.array(indices)

    def train_model(self, batch_size, lr, epochs):
        X_tensor = torch.tensor(self.X, dtype=torch.float32)
        y_tensor = torch.tensor(self.y, dtype=torch.long)

        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=True)

        self.model = ChatbotModel(self.X.shape[1], len(self.intents))

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)

        for epoch in range(epochs):
            running_loss = 0.0

            for i, (inputs, labels) in enumerate(loader):
                optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                print(f"Epochs: {epoch + 1}, Loss:{running_loss / len(loader):.4f}")

    def save_model(self, model_path, dimensions_path):
        torch.save(self.model.state_dict(), model_path)

        with open(dimensions_path, "w") as f:
            json.dump(
                {"input_size": self.X.shape[1], "output_size": len(self.intents)}, f
            )

    def load_model(self, model_path, dimensions_path):
        with open(dimensions_path, "r") as f:
            dimensions = json.load(f)
        self.model = ChatbotModel(dimensions["input_size"], dimensions["output_size"])
        self.model.load_state_dict(torch.load(model_path, weights_only=True))

    def process_message(self, input_message):
        words = self.tokenize_and_lemmatize(input_message)
        bag = self.bag_of_words(words)
        bag_tensor = torch.tensor([bag], dtype=torch.float32)

        self.model.eval()
        with torch.no_grad():
            predicitions = self.model(bag_tensor)
        predicted_class_index = torch.argmax(predicitions, dim=1).item()
        predicted_intent = self.intents[predicted_class_index]

        # Pass the message AND this assistant, so feature functions can reuse
        # the already-loaded spaCy pipeline (NER + part-of-speech tagging).
        if self.function_mappings:
            if predicted_intent in self.function_mappings:
                self.function_mappings[predicted_intent](input_message, self)

        if self.intents_responses[predicted_intent]:
            return random.choice(self.intents_responses[predicted_intent])
        else:
            return None


def get_stocks(message=None, assistant=None):
    portfolio = ["AAPL", "META", "NVDA", "GS"]
    print("Your portfolio:")
    for ticker in portfolio:
        try:
            data = yf.Ticker(ticker).fast_info
            price = data["last_price"]
            print(f"  {ticker}: ${price:,.2f}")
        except Exception:
            print(f"  {ticker}: price unavailable")


def get_price(message, assistant=None):
    doc = assistant.entity(message)

    quantity = 1
    for ent in doc.ents:
        if ent.label_ in ("CARDINAL", "QUANTITY"):
            digits = re.sub(r"[^\d]", "", ent.text)
            if digits:
                quantity = int(digits)
                break

    item = None
    for token in doc:
        if token.pos_ in ("NOUN", "PROPN"):
            candidate = token.lemma_.lower()
            if candidate in PRICE_LIST:
                item = candidate
                break

    if item in PRICE_LIST:
        price = PRICE_LIST[item]
        total = quantity * price
        print(f"{quantity} {item} x {price} = ${total:.2f}")
    else:
        name = f"{item}" if item else "that"
        print(f"Sorry, I don't have a price for {name}")


if __name__ == "__main__":
    assistant = ChatbotAssistant(
        "intents.json",
        function_mappings={"stocks": get_stocks, "price": get_price},
    )
    MODEL_PATH = "chatbot_model.pth"
    DIMENSION_PATH = "dimensions.json"
    print("Parsing Intentions...")
    assistant.parse_intents()
    if not os.path.exists(MODEL_PATH):
        assistant.prepare_data()
        assistant.train_model(batch_size=8, lr=0.01, epochs=100)
        assistant.save_model(MODEL_PATH, DIMENSION_PATH)
    else:
        print("Model Loading...")
        assistant.load_model(MODEL_PATH, DIMENSION_PATH)
    while True:
        message = input("Enter Message: ")

        if message == "/quit":
            break
        msg = assistant.process_message(message)
        if msg:
            print(msg)
