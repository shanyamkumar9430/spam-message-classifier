# Spam Message Classifier

A small NLP project that checks whether an SMS-style message is **spam** or
**ham** (normal). I wrote Multinomial Naive Bayes myself in plain Python —
no scikit-learn — so I can explain the maths step by step in interviews.

## How it works

1. **Tokenize** the message into lowercase words, plus a few simple signals:
   a link (`__url__`), money words (`__money__`), an exclamation mark, a long
   number (like a phone number).
2. **Train**: count how often each word appears in spam messages and in ham
   messages.
3. **Predict**: for a new message, add the log-probability of each word for
   both classes and pick the higher score. Log-probabilities are used because
   multiplying many small probabilities underflows to zero.
4. **Laplace smoothing** (+1 to every word count) so a word never seen in
   training does not make a whole class impossible.

## Data — honest note

`data/messages.csv` has **160 messages (80 spam, 80 ham) that I wrote myself**
as demo data, including some tricky ones: bank OTP and debit alerts (ham that
looks spammy) and polite job/scholarship scams (spam that looks normal).
This is **not** a real SMS dataset, so the score below only shows the method
works on this small set. Real spam data is also not 50-50 balanced like this.
Next step would be training on a real public dataset like the UCI SMS Spam
Collection.

## Results (verified by running `main.py`)

Train/test split: 120 train / 40 test, stratified, fixed seed so the split is
the same every run. Vocabulary: 321 words.

| Metric | Value |
|---|---|
| Accuracy | 90.00% |
| Precision | 94.44% |
| Recall | 85.00% |
| F1 score | 0.895 |
| Confusion | TP=17, FP=1, TN=19, FN=3 |

Precision and recall both matter here: blocking a real bank message (false
positive) is as bad as letting spam through (false negative).

## What was tough

The mistakes are the interesting part. The model missed polite scams like
*"Dear student, your scholarship amount is approved. Share your account
details to receive it"* because those words also appear in normal college
messages. And it flagged a real bank debit alert as spam because `Rs` +
account words are common in spam. Word counting alone cannot understand
intent — that is where TF-IDF weighting or a bigger real dataset would help.

## Run it

No external packages needed, only Python 3.

```bash
python3 main.py
python3 main.py "You won Rs 10000, click here to claim your prize"
python3 -m unittest -v
```

12 tests pass (tokenizer signals, dataset balance, split sizes with no
overlap, obvious spam/ham, probabilities adding to 1, unseen words and empty
message not crashing).

## Files

- `spam_classifier.py` — tokenizer, Naive Bayes model, evaluation metrics
- `main.py` — trains, prints metrics, predicts sample or your own message
- `data/messages.csv` — 160 demo messages (label, message)
- `test_spam_classifier.py` — 12 unit tests
- `requirements.txt` — no dependencies

## What I learned

- Why Naive Bayes works well for text even with a "naive" independence assumption
- Log-probabilities and Laplace smoothing, and why both are needed
- Precision vs recall with a real example: for spam filters, both errors hurt
