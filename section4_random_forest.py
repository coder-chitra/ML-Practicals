"""
SECTION IV - RANDOM FOREST
==========================
1. MNIST handwritten digits
2. Mental health data (RF_MentalHealthdata.csv)
3. Customer purchase data (CustomerPurchase.csv) + the 5 new customers from the question

Run:  python section4_random_forest.py
Needs: pip install pandas scikit-learn tensorflow   (tensorflow only to download MNIST)
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def evaluate(name, y_true, y_pred):
    print(f"{name} accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(confusion_matrix(y_true, y_pred))
    print("Classification report:")
    print(classification_report(y_true, y_pred, zero_division=0))


# =====================================================================
# 1. MNIST
# =====================================================================
def task1_mnist():
    print("=" * 70)
    print("1. RANDOM FOREST ON MNIST")
    print("=" * 70)
    try:
        from tensorflow.keras.datasets import mnist
        (X_tr, y_tr), (X_te, y_te) = mnist.load_data()      # 60000 train + 10000 test images
        X_tr = X_tr.reshape(len(X_tr), -1) / 255.0          # 28x28 image -> 784 numbers (0..1)
        X_te = X_te.reshape(len(X_te), -1) / 255.0
        print("Loaded real MNIST:", X_tr.shape, X_te.shape)
    except Exception as e:                                   # no internet -> small digits set
        from sklearn.datasets import load_digits
        print("Could not download MNIST (", type(e).__name__, ") -> using sklearn's 8x8 digits instead.")
        X, y = load_digits(return_X_y=True)
        X_tr, X_te, y_tr, y_te = train_test_split(X / 16.0, y, test_size=0.2,
                                                  random_state=42, stratify=y)

    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_tr, y_tr)                                       # grow 100 trees
    pred = rf.predict(X_te)                                  # trees vote, majority wins
    evaluate("MNIST", y_te, pred)


# =====================================================================
# 2. MENTAL HEALTH
# =====================================================================
def task2_mental():
    print("=" * 70)
    print("2. RANDOM FOREST ON MENTAL HEALTH DATA")
    print("=" * 70)
    df = pd.read_csv("RF_MentalHealthdata.csv")
    X = pd.get_dummies(df.drop(columns=["Mental_Health"]))   # text columns -> 0/1 columns
    y = df["Mental_Health"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25,
                                              random_state=42, stratify=y)
    rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_tr, y_tr)
    evaluate("Mental health", y_te, rf.predict(X_te))
    print("(Only 8 rows in this file, so only 2 are tested - accuracy is just for practice.)")

    imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("\nMost important columns:\n", imp.head(5).round(3).to_string())

    new = pd.DataFrame([[26, "Female", "Student", 5, "High", "Yes"]],
                       columns=["Age", "Gender", "Occupation", "Sleep_Hours",
                                "Work_Stress", "Family_History"])
    new_enc = pd.get_dummies(new).reindex(columns=X.columns, fill_value=0)
    print("\nNew person", new.to_dict("records")[0], "->", rf.predict(new_enc)[0], "\n")


# =====================================================================
# 3. CUSTOMER PURCHASE
# =====================================================================
def task3_customer():
    print("=" * 70)
    print("3. RANDOM FOREST ON CUSTOMER PURCHASE DATA")
    print("=" * 70)
    df = pd.read_csv("CustomerPurchase.csv")                 # load with Pandas
    X = pd.get_dummies(df.drop(columns=["Purchase"]),        # preprocess categories
                       columns=["Gender", "Membership_Type"])
    y = df["Purchase"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25,   # train/test split
                                              random_state=42, stratify=y)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)    # create
    rf.fit(X_tr, y_tr)                                                # train
    evaluate("Customer purchase", y_te, rf.predict(X_te))             # accuracy, matrix, report

    # ---- the 5 new customers given in the question ----
    test_data = pd.DataFrame([
        [26, "Female", 5000, 85, "Basic"],
        [38, "Male", 7000, 35, "Premium"],
        [32, "Female", 35000, 78, "Gold"],
        [48, "Male", 65000, 20, "Premium"],
        [23, "Male", 18000, 65, "Basic"]
    ], columns=["Age", "Gender", "Annual_Income", "Spending_Score", "Membership_Type"])

    # Same encoding as training; reindex makes columns identical and in the same order
    test_enc = pd.get_dummies(test_data, columns=["Gender", "Membership_Type"])
    test_enc = test_enc.reindex(columns=X.columns, fill_value=0)

    out = test_data.copy()
    out["Predicted_Purchase"] = rf.predict(test_enc)
    print("Predictions for the new customers:")
    print(out.to_string(index=False), "\n")


if __name__ == "__main__":
    task1_mnist()
    task2_mental()
    task3_customer()
