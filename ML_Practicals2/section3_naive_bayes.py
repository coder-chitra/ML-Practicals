"""
SECTION III - NAIVE BAYES
=========================
1. Multinomial Naive Bayes  -> classify sentences into 4 topics   (text data)
2. Naive Bayes (optimal / max-posterior) classifier on student performance (numbers)
3. Naive Bayes on Weather.csv (categories)

Run:  python section3_naive_bayes.py
Needs: pip install pandas numpy scikit-learn  (keep the CSV files in the same folder)
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB, GaussianNB, CategoricalNB
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# =====================================================================
# 1. MULTINOMIAL NAIVE BAYES (built from scratch, then checked vs sklearn)
# =====================================================================
class MyMultinomialNB:
    """
    P(class | words)  is proportional to  P(class) * P(word1|class) * P(word2|class) * ...
    We work with logs so tiny numbers don't vanish; alpha=1 is Laplace smoothing
    (adds 1 to every word count so an unseen word never gives probability 0).
    """
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        self.classes = np.unique(y)
        V = X.shape[1]                                          # vocabulary size
        self.log_prior, self.log_like = {}, {}
        for c in self.classes:
            Xc = X[y == c]
            self.log_prior[c] = np.log(len(Xc) / len(X))        # P(class)
            word_counts = Xc.sum(axis=0) + self.alpha           # count of each word in class
            self.log_like[c] = np.log(word_counts / word_counts.sum())   # P(word | class)
            # (word_counts.sum() == total words in class + alpha*V)
        return self

    def log_posteriors(self, X):
        return np.column_stack([self.log_prior[c] + X @ self.log_like[c]
                                for c in self.classes])

    def predict(self, X):
        return self.classes[np.argmax(self.log_posteriors(X), axis=1)]

    def predict_proba(self, X):
        lp = self.log_posteriors(X)
        lp = lp - lp.max(axis=1, keepdims=True)
        p = np.exp(lp)
        return p / p.sum(axis=1, keepdims=True)


def task1_multinomial():
    print("=" * 70)
    print("1. MULTINOMIAL NAIVE BAYES - TEXT CLASSIFICATION")
    print("=" * 70)
    df = pd.read_csv("multinomial_naive_bayes_text_dataset for slip.csv")
    print("Class counts:\n", df["Label"].value_counts().to_string(), "\n")

    X_text_tr, X_text_te, y_tr, y_te = train_test_split(
        df["Text"], df["Label"], test_size=0.2, random_state=42, stratify=df["Label"])

    # Optional tweak: CountVectorizer(stop_words="english") ignores filler words like
    # "the", "a", "is". It often helps a little, but results vary with the random split.
    vec = CountVectorizer(lowercase=True)                # sentence -> word-count vector
    X_tr = vec.fit_transform(X_text_tr).toarray()
    X_te = vec.transform(X_text_te).toarray()
    print("Vocabulary size:", X_tr.shape[1], "words")

    model = MyMultinomialNB(alpha=1.0).fit(X_tr, y_tr.values)
    pred = model.predict(X_te)
    print("\nAccuracy (from scratch):", round(accuracy_score(y_te, pred), 4))
    print(classification_report(y_te, pred, zero_division=0))

    check = MultinomialNB(alpha=1.0).fit(X_tr, y_tr)
    same = (check.predict(X_te) == pred).all()
    print("sklearn MultinomialNB gives identical predictions:", same)

    print("\nPredicting brand-new sentences:")
    new = ["The team won the cricket match by five wickets",
           "The government announced new election rules",
           "The new phone has a fast processor and smart software",
           "The singer released a new album and a film song"]
    P = model.predict_proba(vec.transform(new).toarray())
    for s, p in zip(new, P):
        best = model.classes[p.argmax()]
        probs = ", ".join(f"{c}={v:.2f}" for c, v in zip(model.classes, p))
        print(f"  '{s}'\n     -> {best}   ({probs})")
    print()


# =====================================================================
# 2. NAIVE BAYES OPTIMAL (MAXIMUM POSTERIOR) CLASSIFIER - numeric data
# =====================================================================
class MyGaussianNB:
    """
    For numbers we assume each feature follows a bell curve (Gaussian) inside each class.
    posterior  is proportional to  P(class) * product of Gaussian(feature | class mean, variance)
    The 'optimal' decision = the class with the HIGHEST posterior.
    """
    def fit(self, X, y):
        self.classes = np.unique(y)
        self.prior = {c: np.mean(y == c) for c in self.classes}
        self.mean = {c: X[y == c].mean(axis=0) for c in self.classes}
        self.var = {c: X[y == c].var(axis=0) + 1e-9 for c in self.classes}
        return self

    def log_posteriors(self, X):
        out = []
        for c in self.classes:
            ll = -0.5 * np.log(2 * np.pi * self.var[c]) - (X - self.mean[c]) ** 2 / (2 * self.var[c])
            out.append(np.log(self.prior[c]) + ll.sum(axis=1))
        return np.column_stack(out)

    def predict_proba(self, X):
        lp = self.log_posteriors(X)
        lp = lp - lp.max(axis=1, keepdims=True)
        p = np.exp(lp)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes[np.argmax(self.log_posteriors(X), axis=1)]


def task2_student():
    print("=" * 70)
    print("2. NAIVE BAYES OPTIMAL CLASSIFIER - STUDENT PERFORMANCE")
    print("=" * 70)
    df = pd.read_csv("naive_bayes_student_performance_dataset.csv")
    X = df.drop(columns=["Result"]).values
    y = df["Result"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    model = MyGaussianNB().fit(X_tr, y_tr)
    pred = model.predict(X_te)
    print("Priors:", {str(c): round(float(p), 3) for c, p in model.prior.items()})
    print("Accuracy (from scratch):", round(accuracy_score(y_te, pred), 4))
    print("Confusion matrix (rows=actual, cols=predicted, order",
          list(model.classes), "):\n", confusion_matrix(y_te, pred, labels=model.classes))
    print(classification_report(y_te, pred, zero_division=0))
    print("sklearn GaussianNB gives identical predictions:",
          (GaussianNB().fit(X_tr, y_tr).predict(X_te) == pred).all())

    new = np.array([[85.0, 3.5, 70.0, 88.0],      # strong student
                    [55.0, 1.0, 40.0, 45.0]])     # weak student
    P = model.predict_proba(new)
    print("\nNew students:  [Attendance, StudyHours, PrevMarks, Assignment%]")
    for row, p in zip(new, P):
        print(f"  {row.tolist()} -> posterior " +
              ", ".join(f"{c}={v:.3f}" for c, v in zip(model.classes, p)) +
              f"  => predict {model.classes[p.argmax()]}")
    print()


# =====================================================================
# 3. NAIVE BAYES ON WEATHER.CSV (categorical data, step by step)
# =====================================================================
def task3_weather():
    print("=" * 70)
    print("3. NAIVE BAYES - WEATHER (PLAY TENNIS)")
    print("=" * 70)
    df = pd.read_csv("Weather.csv")
    print(df.to_string(index=False), "\n")

    # Encode: each text value -> a number (Naive Bayes only counts, so any label works)
    encoders = {}
    enc = df.copy()
    for col in df.columns:
        encoders[col] = LabelEncoder().fit(df[col])
        enc[col] = encoders[col].transform(df[col])
    X = enc.drop(columns=["Play"]).values
    y = enc["Play"].values
    features = list(df.columns[:-1])
    n_values = [len(encoders[f].classes_) for f in features]

    # --- training = just counting ---
    classes = np.unique(y)
    prior = {c: np.mean(y == c) for c in classes}
    def likelihood(i, v, c):
        Xc = X[y == c]
        return ((Xc[:, i] == v).sum() + 1) / (len(Xc) + n_values[i])   # Laplace smoothing

    def posteriors(row):
        score = {c: prior[c] * np.prod([likelihood(i, v, c) for i, v in enumerate(row)])
                 for c in classes}
        total = sum(score.values())
        return {c: s / total for c, s in score.items()}, score

    # --- predict a new day, showing every step ---
    day = {"Outlook": "Sunny", "Temperature": "Cool", "Humidity": "High", "Wind": "Strong"}
    row = [encoders[f].transform([day[f]])[0] for f in features]
    print("New day:", day)
    for c in classes:
        name = encoders["Play"].inverse_transform([c])[0]
        print(f"\n  P(Play={name}) = {prior[c]:.4f}")
        for i, f in enumerate(features):
            print(f"    P({f}={day[f]} | Play={name}) = {likelihood(i, row[i], c):.4f}")
    post, score = posteriors(row)
    print()
    for c in classes:
        name = encoders["Play"].inverse_transform([c])[0]
        print(f"  Score(Play={name}) = {score[c]:.6f}   Posterior = {post[c]:.4f}")
    best = max(post, key=post.get)
    print("\n  PREDICTION (max posterior):", encoders["Play"].inverse_transform([best])[0])

    # --- accuracy on the training table, and cross-check with sklearn ---
    pred_all = [max(posteriors(r)[0], key=posteriors(r)[0].get) for r in X]
    print("\nAccuracy on all 14 rows (from scratch):", round(np.mean(np.array(pred_all) == y), 4))
    sk = CategoricalNB(alpha=1.0).fit(X, y)
    print("sklearn CategoricalNB agrees with scratch posterior:",
          np.allclose(sk.predict_proba([row])[0], [post[c] for c in classes]))
    print()


if __name__ == "__main__":
    task1_multinomial()
    task2_student()
    task3_weather()
