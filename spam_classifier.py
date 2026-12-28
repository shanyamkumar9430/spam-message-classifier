"""Spam message classifier using Multinomial Naive Bayes.

I wrote the Naive Bayes maths myself instead of using scikit-learn,
so I can explain every step in an interview:
  1. Count how often each word appears in spam and in ham (normal) messages.
  2. For a new message, multiply the word probabilities for each class.
     (In code we add log-probabilities, because multiplying many small
     numbers underflows to zero.)
  3. Laplace smoothing (+1) stops unseen words from making a class impossible.
"""

import csv
import math
import re
from collections import Counter, defaultdict

LABELS = ("ham", "spam")


def tokenize(text):
    """Lowercase words/numbers, plus a few simple spam signals."""
    text = text.lower()
    tokens = re.findall(r"[a-z0-9]+", text)
    if "http" in text or "www." in text or ".com" in text or ".in/" in text:
        tokens.append("__url__")
    if any(symbol in text for symbol in ("₹", "rs.", "rs ", "$")):
        tokens.append("__money__")
    if "!" in text:
        tokens.append("__exclaim__")
    if re.search(r"\d{5,}", text):
        tokens.append("__long_number__")
    return tokens


def load_messages(path):
    """Read the CSV file. Returns a list of (label, message) tuples."""
    rows = []
    with open(path, newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            label = row["label"].strip().lower()
            message = row["message"].strip()
            if label in LABELS and message:
                rows.append((label, message))
    return rows


def train_test_split(rows, test_ratio=0.25, seed=42):
    """Stratified split: same spam/ham ratio in train and test.

    A tiny hand-written shuffle (linear congruential generator) keeps
    the split identical on every run without importing random state.
    """
    import random

    rng = random.Random(seed)
    train, test = [], []
    for label in LABELS:
        group = [row for row in rows if row[0] == label]
        rng.shuffle(group)
        cut = int(len(group) * (1 - test_ratio))
        train.extend(group[:cut])
        test.extend(group[cut:])
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


class SpamClassifier:
    def __init__(self, alpha=1.0):
        self.alpha = alpha  # Laplace smoothing strength
        self.class_counts = Counter()
        self.word_counts = defaultdict(Counter)
        self.vocabulary = set()
        self.total_words = Counter()

    def fit(self, rows):
        for label, message in rows:
            self.class_counts[label] += 1
            for token in tokenize(message):
                self.word_counts[label][token] += 1
                self.vocabulary.add(token)
                self.total_words[label] += 1
        return self

    def _log_score(self, label, tokens):
        total_docs = sum(self.class_counts.values())
        score = math.log(self.class_counts[label] / total_docs)
        denominator = self.total_words[label] + self.alpha * len(self.vocabulary)
        for token in tokens:
            count = self.word_counts[label][token]
            score += math.log((count + self.alpha) / denominator)
        return score

    def predict(self, message):
        tokens = tokenize(message)
        scores = {label: self._log_score(label, tokens) for label in LABELS}
        return max(scores, key=scores.get)

    def predict_proba(self, message):
        """Turn log-scores back into probabilities that add up to 1."""
        tokens = tokenize(message)
        scores = {label: self._log_score(label, tokens) for label in LABELS}
        highest = max(scores.values())
        exp_scores = {label: math.exp(s - highest) for label, s in scores.items()}
        total = sum(exp_scores.values())
        return {label: value / total for label, value in exp_scores.items()}

    def top_words(self, label, n=10):
        return self.word_counts[label].most_common(n)


def evaluate(model, rows):
    """Accuracy, precision, recall, F1 and the confusion counts.

    Spam is the positive class: precision asks "of the messages I called
    spam, how many really were?", recall asks "of the real spam, how
    much did I catch?". For a spam filter both matter - blocking a real
    bank OTP (false positive) is as bad as letting spam through.
    """
    tp = fp = tn = fn = 0
    for label, message in rows:
        predicted = model.predict(message)
        if label == "spam" and predicted == "spam":
            tp += 1
        elif label == "ham" and predicted == "spam":
            fp += 1
        elif label == "ham" and predicted == "ham":
            tn += 1
        else:
            fn += 1

    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "total": total,
    }
