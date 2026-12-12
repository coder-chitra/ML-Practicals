"""
SECTION I - NEURAL NETWORKS
===========================
Part A : AND, OR, NAND, NOR, XOR gates          -> questions (a), (b), (d), (h)
Part B : Iris, Diabetes, Heart classifiers      -> questions (e), (f), (g)

Run:  python section1_neural_networks.py
Needs: pip install tensorflow scikit-learn pandas numpy
Keep iris.csv, heart.csv (and diabetes.csv if you have it) in the same folder.
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"          # hide TensorFlow's noisy messages
import itertools
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


def set_seed(seed=42):
    """Same seed -> same random starting weights -> same result every run."""
    keras.utils.set_random_seed(seed)


# =====================================================================
# PART A : LOGIC GATES
# =====================================================================
# The 4 possible inputs of any 2-input gate
X_gate = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype="float32")

# The correct output of each gate for those 4 inputs (the "truth table")
gates = {
    "AND":  np.array([0, 0, 0, 1]),
    "OR":   np.array([0, 1, 1, 1]),
    "NAND": np.array([1, 1, 1, 0]),
    "NOR":  np.array([1, 0, 0, 0]),
    "XOR":  np.array([0, 1, 1, 0]),
    "XNOR": np.array([1, 0, 0, 1]),   # bonus: opposite of XOR
}


def train_gate(name, y, hidden_units=None, epochs=300, lr=0.1):
    """
    hidden_units=None -> ONE single neuron (input -> output)
    hidden_units=4    -> input -> 4 hidden neurons -> output
    """
    set_seed(42)
    model = keras.Sequential([keras.Input(shape=(2,))])
    if hidden_units:
        model.add(layers.Dense(hidden_units, activation="tanh"))   # hidden layer
    model.add(layers.Dense(1, activation="sigmoid"))               # output neuron: 0..1

    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(X_gate, y, epochs=epochs, batch_size=4, verbose=0)   # all 4 rows at once

    prob = model.predict(X_gate, verbose=0).ravel()
    pred = (prob > 0.5).astype(int)                  # above 0.5 -> 1, else 0
    acc = (pred == y).mean() * 100
    kind = "single neuron" if hidden_units is None else f"hidden layer ({hidden_units})"
    print(f"{name:5s} | {kind:20s} | predicted={pred} | actual={y} | accuracy={acc:5.1f}%")
    return acc


def part_a():
    print("=" * 78)
    print("PART A - LOGIC GATES WITH A SINGLE NEURON (no hidden layer)")
    print("=" * 78)
    for name, y in gates.items():
        train_gate(name, y)

    print("\nSame XOR / XNOR, but now WITH a hidden layer (4 neurons):")
    train_gate("XOR", gates["XOR"], hidden_units=4)
    train_gate("XNOR", gates["XNOR"], hidden_units=4)

    print("""
COMMENTS (write these in your answer)
-------------------------------------
* AND, OR, NAND, NOR are LINEARLY SEPARABLE: one straight line can split the 0s
  from the 1s, so a single neuron learns them with 100% accuracy.
* XOR is NOT linearly separable: class 1 points (0,1),(1,0) and class 0 points
  (0,0),(1,1) sit diagonally, so no single straight line separates them. A single
  neuron can get at most 3 of 4 right. This is the classic limitation of the
  perceptron (Minsky & Papert).
* Adding a HIDDEN LAYER lets the network combine two lines into a non-linear
  boundary, so XOR is then learned correctly.
* NAND/NOR do NOT show the inability - they work. The inability belongs to XOR/XNOR.
""")


# =====================================================================
# PART B : REAL DATASETS + HYPERPARAMETER TUNING
# =====================================================================
def prepare(X_df, y_series):
    """Turn text into numbers, split train/test, and scale the features."""
    X_df = pd.get_dummies(X_df)                          # text columns -> numeric columns
    y = LabelEncoder().fit_transform(y_series)           # labels -> 0, 1, 2 ...
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_df.values.astype("float32"), y,
        test_size=0.2, random_state=42, stratify=y)      # 80% learn, 20% exam
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)                    # learn scale from TRAIN only
    X_te = scaler.transform(X_te)                        # apply same scale to TEST
    return X_tr, X_te, y_tr, y_te


def build_model(n_features, n_classes, hidden, lr):
    model = keras.Sequential([keras.Input(shape=(n_features,))])
    for units in hidden:                                 # e.g. (16, 8) = two hidden layers
        model.add(layers.Dense(units, activation="relu"))
    if n_classes == 2:                                   # yes / no problem
        model.add(layers.Dense(1, activation="sigmoid"))
        loss = "binary_crossentropy"
    else:                                                # 3+ classes (Iris)
        model.add(layers.Dense(n_classes, activation="softmax"))
        loss = "sparse_categorical_crossentropy"
    model.compile(optimizer=keras.optimizers.Adam(lr), loss=loss, metrics=["accuracy"])
    return model


def tune(X_tr, X_te, y_tr, y_te, name):
    n_classes = len(np.unique(y_tr))
    learning_rates = [0.1, 0.01, 0.001]
    architectures = [(8,), (16, 8), (32, 16)]
    epochs_list = [30, 60, 100]

    rows = []
    for lr, arch, ep in itertools.product(learning_rates, architectures, epochs_list):
        set_seed(42)
        model = build_model(X_tr.shape[1], n_classes, arch, lr)
        model.fit(X_tr, y_tr, epochs=ep, batch_size=16, verbose=0)
        _, acc = model.evaluate(X_te, y_te, verbose=0)
        rows.append({"learning_rate": lr, "architecture": str(arch),
                     "epochs": ep, "test_accuracy": round(float(acc), 4)})

    df = pd.DataFrame(rows).sort_values("test_accuracy", ascending=False)
    print(f"\n===== {name}: {len(df)} experiments =====")
    print("Top 5:")
    print(df.head(5).to_string(index=False))
    print("Worst 1:")
    print(df.tail(1).to_string(index=False))
    for col in ["learning_rate", "architecture", "epochs"]:
        print(f"\nAverage test accuracy by {col}:")
        print(df.groupby(col)["test_accuracy"].mean().round(4).to_string())
    return df


def part_b():
    print("\n" + "=" * 78)
    print("PART B - IRIS, DIABETES, HEART")
    print("=" * 78)

    # ---------- (e) IRIS ----------
    iris = pd.read_csv("iris.csv")
    tune(*prepare(iris.drop(columns=["species"]), iris["species"]), "IRIS")

    # ---------- (f) DIABETES ----------
    # The diabetes file was "provided in class" (not attached). Put it in this
    # folder as diabetes.csv. For the Pima dataset the answer column is "Outcome".
    if os.path.exists("diabetes.csv"):
        diab = pd.read_csv("diabetes.csv")
        target = "Outcome"                               # change if your column differs
        tune(*prepare(diab.drop(columns=[target]), diab[target]), "DIABETES")
    else:
        print("\n[DIABETES skipped] diabetes.csv not found in this folder.")

    # ---------- (g) HEART ----------
    heart = pd.read_csv("heart.csv")
    # In this file 'ca' and 'thal' contain '?' for missing values -> make them numbers
    for col in ["ca", "thal"]:
        heart[col] = pd.to_numeric(heart[col], errors="coerce")
        heart[col] = heart[col].fillna(heart[col].median())
    # 'heartdisease' is 0..4. Make it 2 classes: 0 = healthy, 1 = disease present
    y_heart = (heart["heartdisease"] > 0).astype(int)
    tune(*prepare(heart.drop(columns=["heartdisease"]), y_heart), "HEART")


if __name__ == "__main__":
    part_a()
    part_b()
