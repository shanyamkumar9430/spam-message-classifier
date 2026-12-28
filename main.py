"""Train the spam classifier, print test results, try sample messages.

Run:
    python3 main.py
    python3 main.py "You won Rs 10000, click here to claim"
"""

import os
import sys

from spam_classifier import SpamClassifier, evaluate, load_messages, train_test_split

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "messages.csv")

SAMPLES = [
    "Congratulations! You won Rs 50000. Click www.prize-now.com to claim",
    "Hi Rahul, are we meeting at the library at 5 pm?",
    "Your KYC is expired, update now or your account will be blocked",
    "Please send me the python notes when you are free",
]


def main():
    rows = load_messages(DATA_PATH)
    train, test = train_test_split(rows, test_ratio=0.25, seed=42)

    model = SpamClassifier(alpha=1.0).fit(train)
    result = evaluate(model, test)

    print(f"Dataset: {len(rows)} messages "
          f"({sum(1 for r in rows if r[0] == 'spam')} spam, "
          f"{sum(1 for r in rows if r[0] == 'ham')} ham) - small demo data, see README")
    print(f"Train: {len(train)}   Test: {len(test)}   Vocabulary: {len(model.vocabulary)} words")
    print(f"Accuracy : {result['accuracy']:.2%}")
    print(f"Precision: {result['precision']:.2%}  (spam calls that were really spam)")
    print(f"Recall   : {result['recall']:.2%}  (real spam that was caught)")
    print(f"F1 score : {result['f1']:.3f}")
    print(f"Confusion: TP={result['tp']} FP={result['fp']} "
          f"TN={result['tn']} FN={result['fn']}")
    print("\nMost common spam words:", [w for w, _ in model.top_words("spam", 8)])
    print("Most common ham words :", [w for w, _ in model.top_words("ham", 8)])

    messages = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else SAMPLES
    print("\nPredictions:")
    for message in messages:
        proba = model.predict_proba(message)
        print(f"  [{model.predict(message).upper():4s} "
              f"spam={proba['spam']:.1%}] {message}")


if __name__ == "__main__":
    main()
