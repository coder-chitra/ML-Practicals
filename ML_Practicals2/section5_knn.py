"""
SECTION V - K-NEAREST NEIGHBOURS (k-NN)
=======================================
1. Predict Sugar (0/1) from BMI and Age, k = 3
2. Classify a Brightness/Saturation point (Red or Blue)
3. k-NN on the Iris dataset
4. k-NN on StudentResult.csv (Pass / Fail) with the 4 test students

Run:  python section5_knn.py
Needs: pip install pandas numpy scikit-learn   (keep iris.csv, StudentResult.csv here)
"""
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def knn_explain(train_X, train_y, query, k, feature_names):
    """k-NN by hand: distance to every point -> sort -> take k nearest -> vote."""
    train_X = np.array(train_X, dtype=float)
    query = np.array(query, dtype=float)
    dist = np.sqrt(((train_X - query) ** 2).sum(axis=1))        # Euclidean distance
    order = np.argsort(dist)
    table = pd.DataFrame(train_X, columns=feature_names)
    table["Class"] = train_y
    table["Distance"] = dist.round(3)
    table = table.iloc[order].reset_index(drop=True)
    table.index += 1
    table.index.name = "Rank"
    print(table.to_string())
    nearest = list(table["Class"].iloc[:k])
    vote = Counter(nearest)
    answer = vote.most_common(1)[0][0]
    print(f"\n{k} nearest neighbours' classes: {nearest}  -> votes {dict(vote)}")
    print(f"PREDICTED CLASS for {query.tolist()}: {answer}\n")
    return answer


# =====================================================================
# 1. SUGAR FROM BMI AND AGE (k = 3)
# =====================================================================
def task1_sugar():
    print("=" * 70)
    print("1. PREDICT SUGAR FROM BMI AND AGE (k = 3)")
    print("=" * 70)
    data = pd.DataFrame({
        "BMI":   [33.6, 26.6, 23.4, 43.1, 35.3, 35.9, 36.7, 25.7, 23.3, 31],
        "Age":   [50,   30,   40,   67,   23,   67,   45,   46,   29,   56],
        "Sugar": [1,    0,    0,    0,    1,    1,    1,    0,    0,    1],   # 'O' in the PDF = 0
    })
    # The question gives no test patient, so we pick an example one. CHANGE IT freely.
    new_patient = [32.0, 48.0]          # BMI = 32, Age = 48
    print("Training data:\n", data.to_string(index=False), "\n")
    print("New patient (example): BMI =", new_patient[0], " Age =", new_patient[1], "\n")

    X, y = data[["BMI", "Age"]].values, data["Sugar"].values
    knn_explain(X, y, new_patient, 3, ["BMI", "Age"])

    # Same thing with the library, with and without scaling
    sk = KNeighborsClassifier(n_neighbors=3).fit(X, y)
    print("sklearn k-NN (raw numbers)   ->", sk.predict([new_patient])[0])
    sc = StandardScaler().fit(X)
    sk2 = KNeighborsClassifier(n_neighbors=3).fit(sc.transform(X), y)
    print("sklearn k-NN (scaled numbers) ->", sk2.predict(sc.transform([new_patient]))[0])
    print("(If these two differ, it is because Age has bigger numbers than BMI and\n"
          " dominates the distance when we do not scale.)\n")


# =====================================================================
# 2. BRIGHTNESS / SATURATION
# =====================================================================
def task2_colour():
    print("=" * 70)
    print("2. CLASSIFY (Brightness=20, Saturation=35)   [k = 3]")
    print("=" * 70)
    X = [[40, 20], [50, 50], [60, 90], [10, 25], [70, 70], [60, 10], [25, 80]]
    y = ["Red", "Blue", "Blue", "Red", "Blue", "Red", "Blue"]
    knn_explain(X, y, [20, 35], 3, ["Brightness", "Saturation"])


# =====================================================================
# 3. IRIS
# =====================================================================
def task3_iris():
    print("=" * 70)
    print("3. k-NN ON THE IRIS DATASET")
    print("=" * 70)
    df = pd.read_csv("iris.csv")
    X, y = df.drop(columns=["species"]).values, df["species"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    sc = StandardScaler().fit(X_tr)
    X_tr_s, X_te_s = sc.transform(X_tr), sc.transform(X_te)

    # choose k using 5-fold cross validation on the TRAINING data only
    print("k  : cross-validation accuracy")
    best_k, best_score = 1, 0
    for k in range(1, 16, 2):
        score = cross_val_score(KNeighborsClassifier(n_neighbors=k), X_tr_s, y_tr, cv=5).mean()
        print(f"{k:2d} : {score:.4f}")
        if score > best_score:
            best_k, best_score = k, score
    print("Best k =", best_k)

    knn = KNeighborsClassifier(n_neighbors=best_k).fit(X_tr_s, y_tr)
    pred = knn.predict(X_te_s)
    print("\nTest accuracy:", round(accuracy_score(y_te, pred), 4))
    print("Confusion matrix:\n", confusion_matrix(y_te, pred, labels=knn.classes_))
    print(classification_report(y_te, pred))

    flower = [[6.0, 2.9, 4.5, 1.5]]
    print("New flower", flower[0], "->", knn.predict(sc.transform(flower))[0], "\n")


# =====================================================================
# 4. STUDENT RESULT
# =====================================================================
def task4_student():
    print("=" * 70)
    print("4. k-NN ON StudentResult.csv  (Pass / Fail)   [k = 3]")
    print("=" * 70)
    df = pd.read_csv("StudentResult.csv")
    X, y = df[["Study_Hours", "Sleep_Hours"]].values, df["Result"].values
    knn = KNeighborsClassifier(n_neighbors=3).fit(X, y)

    test = pd.DataFrame([[5, 6], [8, 8], [2, 5], [7, 7]], columns=["Study_Hours", "Sleep_Hours"])
    test["Predicted_Result"] = knn.predict(test.values)
    print(test.to_string(index=False), "\n")

    # show the working for the first test student
    print("Working for Study=5, Sleep=6:")
    knn_explain(X, y, [5, 6], 3, ["Study_Hours", "Sleep_Hours"])


if __name__ == "__main__":
    task1_sugar()
    task2_colour()
    task3_iris()
    task4_student()
