import os
import unittest

from spam_classifier import (
    SpamClassifier,
    evaluate,
    load_messages,
    tokenize,
    train_test_split,
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "messages.csv")


class TestTokenize(unittest.TestCase):
    def test_lowercase_and_words(self):
        self.assertEqual(tokenize("Hello Rahul"), ["hello", "rahul"])

    def test_url_signal(self):
        self.assertIn("__url__", tokenize("claim at www.prize-now.com"))

    def test_money_and_exclaim_signals(self):
        tokens = tokenize("You won Rs 5000!")
        self.assertIn("__money__", tokens)
        self.assertIn("__exclaim__", tokens)


class TestDataAndSplit(unittest.TestCase):
    def setUp(self):
        self.rows = load_messages(DATA_PATH)

    def test_dataset_size_and_balance(self):
        self.assertEqual(len(self.rows), 160)
        self.assertEqual(sum(1 for r in self.rows if r[0] == "spam"), 80)
        self.assertEqual(sum(1 for r in self.rows if r[0] == "ham"), 80)

    def test_split_sizes_and_no_overlap(self):
        train, test = train_test_split(self.rows)
        self.assertEqual(len(train), 120)
        self.assertEqual(len(test), 40)
        self.assertFalse(set(train) & set(test))

    def test_split_is_repeatable(self):
        first = train_test_split(self.rows)
        second = train_test_split(self.rows)
        self.assertEqual(first, second)


class TestClassifier(unittest.TestCase):
    def setUp(self):
        rows = load_messages(DATA_PATH)
        self.train, self.test = train_test_split(rows)
        self.model = SpamClassifier().fit(self.train)

    def test_obvious_spam(self):
        msg = "Congratulations! You won Rs 50000, click www.prize-now.com to claim now"
        self.assertEqual(self.model.predict(msg), "spam")

    def test_obvious_ham(self):
        msg = "Hi Priya, are we meeting at the library after class?"
        self.assertEqual(self.model.predict(msg), "ham")

    def test_probabilities_add_to_one(self):
        proba = self.model.predict_proba("free offer, claim your prize now")
        self.assertAlmostEqual(proba["spam"] + proba["ham"], 1.0, places=6)

    def test_unseen_words_do_not_crash(self):
        # Laplace smoothing: words never seen in training are still handled.
        self.assertIn(self.model.predict("xylophone zebra quantum"), ("spam", "ham"))

    def test_empty_message_does_not_crash(self):
        self.assertIn(self.model.predict(""), ("spam", "ham"))

    def test_test_set_accuracy_is_high_on_demo_data(self):
        result = evaluate(self.model, self.test)
        self.assertGreaterEqual(result["accuracy"], 0.90)
        self.assertEqual(result["tp"] + result["fp"] + result["tn"] + result["fn"], 40)


if __name__ == "__main__":
    unittest.main()
