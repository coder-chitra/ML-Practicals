# ML Practicals - Complete Beginner Guide

Dec 12, 2026 · @chitra

Every section of your assignment is explained from zero: the idea first, then what the question asks, then the code with a plain-English explanation of each part. All code was run on your own datasets, and each section has its own Python file.

## Before you start

Put all your data files and the five Python files in **one folder**, install four libraries once, then run each file.

1. Install Python 3.10 or newer from python.org.
2. In a terminal, run: `pip install pandas numpy scikit-learn tensorflow`
3. Open a terminal inside your folder and run a file, for example: `python section1_neural_networks.py`

| Section | Topic | Python file | Data files it reads |
| --- | --- | --- | --- |
| I | Neural networks | section1\_neural\_networks.py | iris.csv, heart.csv, diabetes.csv (yours) |
| II | Find-S, Candidate Elimination | section2\_find\_s\_candidate\_elimination.py | enjoysports.txt |
| III | Naive Bayes | section3\_naive\_bayes.py | multinomial\_naive\_bayes\_text\_dataset for slip.csv, naive\_bayes\_student\_performance\_dataset.csv, Weather.csv |
| IV | Random Forest | section4\_random\_forest.py | RF\_MentalHealthdata.csv, CustomerPurchase.csv, MNIST (downloads itself) |
| V | k-NN | section5\_knn.py | iris.csv, StudentResult.csv |

**Three things to know before you submit:**

- **Diabetes data was not attached.** Question I(f) needs it. Save it as `diabetes.csv` in the folder; the code runs it automatically if the answer column is named `Outcome` (change one line if yours differs).
- **MNIST could not be downloaded where I tested.** The code downloads it on your computer. If there is no internet it switches to a smaller digits dataset so it still runs.
- **Question V(1) gives no test patient.** I used an example patient (BMI 32, Age 48). Change it to the one your teacher gives.

Your paper skips part (c) in Section I, so the parts run a, b, d, e, f, g, h. This guide keeps your lettering.

**How every section is built:** first the concepts in plain words, then the question explained, then the code in small pieces with a note on each piece, then the real results from your data and what to write in your answer.

## Section I - Neural Networks

This section builds small "artificial brains" that learn from examples: first logic gates (AND, OR, XOR...), then real medical and flower data.

### Step 1: The concepts

**Neural network.** A function that takes numbers in and gives an answer out. At the start it knows nothing. Training means showing it many examples until it gets good.

**Neuron.** The smallest part. Think of a teacher marking an exam:

- each question has a **weight** (how important it is)
- she adds up the weighted marks
- she adds a **bias** (a bonus or penalty that shifts the total)
- she then decides pass or fail

In maths: `score = (w1 x input1) + (w2 x input2) + bias`.

**Activation function.** Turns the score into the neuron's final output.

| Name | What it does | Where we use it |
| --- | --- | --- |
| sigmoid | Squashes any number into 0 to 1. Above 0.5 means "1" | Output of yes/no problems |
| softmax | Gives one probability per class, all adding to 1 | Output of Iris (3 flower types) |
| relu | Keeps positive numbers, turns negatives to 0. Fast and simple | Hidden layers |
| tanh | Squashes into -1 to 1 | Hidden layer in the XOR demo |

**Layers.** The input layer receives the data. Hidden layers do the thinking in the middle. The output layer gives the answer. A **Sequential, dense** network (your question's words) stacks layers one after another, and every neuron connects to every neuron in the next layer.

**How it learns.** It repeats four steps: (1) guess, (2) measure how wrong the guess was (the **loss**), (3) nudge the weights to be a bit less wrong, (4) repeat. The tool that does the nudging is the **optimiser**; we use one called Adam.

**Hyperparameters.** Settings that you choose, which the network does not learn itself. Your question asks you to tune three:

| Hyperparameter | Plain meaning | Analogy |
| --- | --- | --- |
| Learning rate | Size of each nudge | Step size when walking towards a goal. Too big and you overshoot; too small and it takes forever |
| Epochs | How many times the network sees the whole data | How many times you revise the syllabus |
| Architecture | Number of hidden layers and neurons | How big the brain is |

**Train / test split.** We hide 20% of the data (the "exam"). The network learns from the other 80% (the "textbook") and is scored only on the hidden part. This shows whether it really learned or just memorised.

**Overfitting.** Memorising the textbook instead of understanding it: great training score, poor test score. Too many epochs or too big a network can cause it.

**Scaling.** If one column is 0 to 1 and another is 100 to 500, the big numbers dominate the learning. `StandardScaler` puts all columns on the same footing.

**Linear separability (the key idea for the gates).** Plot the 4 input pairs as points on a graph. A single neuron can only draw **one straight line** to split the 0s from the 1s.

| Gate | Outputs for (0,0), (0,1), (1,0), (1,1) | One straight line enough? |
| --- | --- | --- |
| AND | 0, 0, 0, 1 | Yes |
| OR | 0, 1, 1, 1 | Yes |
| NAND | 1, 1, 1, 0 | Yes |
| NOR | 1, 0, 0, 0 | Yes |
| XOR | 0, 1, 1, 0 | **No** |

In XOR the two 1s are diagonal opposites and so are the two 0s, so no single line separates them. A hidden layer fixes this because it can combine two lines.

### Step 2: The question in plain words

**Part A - (a) AND, (b) OR, (d) XOR, (h) NAND/NOR.** Build a tiny network for each gate, train it on the 4-row truth table, and check if it gets all 4 right. For XOR, explain why one neuron fails.

A trap in (h): it asks you to comment on the "inability" for NAND/NOR. But NAND and NOR **can** be learned by one neuron. Your comment should say they work, in contrast to XOR. Your teacher may have meant XNOR, which does fail, so the code includes it.

**Part B - (e) Iris, (f) Diabetes, (g) Heart.** Build a classifier for each dataset, then try different learning rates, architectures and epochs and compare the test accuracy.

### Step 3: The code, piece by piece

**Piece 1 - the logic gates.** `X_gate` holds the 4 possible inputs and `gates` the correct output for each gate. `train_gate` builds a network with `Dense(1, sigmoid)`: that single layer is one neuron. If you pass `hidden_units=4` it adds a hidden layer first. After training, any output above 0.5 becomes 1.

```python
X_gate = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype="float32")

gates = {
    "AND":  np.array([0, 0, 0, 1]),
    "OR":   np.array([0, 1, 1, 1]),
    "NAND": np.array([1, 1, 1, 0]),
    "NOR":  np.array([1, 0, 0, 0]),
    "XOR":  np.array([0, 1, 1, 0]),
    "XNOR": np.array([1, 0, 0, 1]),
}

def train_gate(name, y, hidden_units=None, epochs=300, lr=0.1):
    set_seed(42)
    model = keras.Sequential([keras.Input(shape=(2,))])
    if hidden_units:
        model.add(layers.Dense(hidden_units, activation="tanh"))
    model.add(layers.Dense(1, activation="sigmoid"))
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(X_gate, y, epochs=epochs, batch_size=4, verbose=0)
    prob = model.predict(X_gate, verbose=0).ravel()
    pred = (prob > 0.5).astype(int)
    acc = (pred == y).mean() * 100
    return acc
```

`set_seed(42)` fixes the random starting weights so you get the same result each run. `binary_crossentropy` is the standard loss for 0/1 answers.

**Piece 2 - prepare the real datasets.** Networks only understand numbers and work best when numbers are on a similar scale, so this function converts text columns to numbers (`get_dummies`), converts labels to 0, 1, 2 (`LabelEncoder`), splits 80/20 and scales. The scaler learns its ranges from the training part only, so no exam information leaks in.

```python
def prepare(X_df, y_series):
    X_df = pd.get_dummies(X_df)
    y = LabelEncoder().fit_transform(y_series)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_df.values.astype("float32"), y,
        test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)
    return X_tr, X_te, y_tr, y_te
```

`stratify=y` keeps the same class mix in the training and test parts.

**Piece 3 - build the network.** `hidden` is a list such as `(16, 8)`, meaning two hidden layers of 16 and 8 neurons: this is your **architecture** setting. Yes/no problems end in one sigmoid neuron. Iris has 3 flower types, so it ends in 3 softmax neurons.

```python
def build_model(n_features, n_classes, hidden, lr):
    model = keras.Sequential([keras.Input(shape=(n_features,))])
    for units in hidden:
        model.add(layers.Dense(units, activation="relu"))
    if n_classes == 2:
        model.add(layers.Dense(1, activation="sigmoid"))
        loss = "binary_crossentropy"
    else:
        model.add(layers.Dense(n_classes, activation="softmax"))
        loss = "sparse_categorical_crossentropy"
    model.compile(optimizer=keras.optimizers.Adam(lr), loss=loss, metrics=["accuracy"])
    return model
```

**Piece 4 - tune.** `itertools.product` makes every combination of 3 learning rates x 3 architectures x 3 epoch counts = 27 experiments. Each builds a fresh network, trains it and records the test accuracy. The file then prints the top 5, the worst one and the average accuracy for each setting.

```python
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
    return df
```

**Piece 5 - run it on your files.** Your heart file needed two fixes: six cells contain `?` for missing values (4 in `ca`, 2 in `thal`), which are replaced by the column median; and `heartdisease` runs 0 to 4, so it is turned into 0 (healthy) and 1 (disease present).

```python
iris = pd.read_csv("iris.csv")
tune(*prepare(iris.drop(columns=["species"]), iris["species"]), "IRIS")

heart = pd.read_csv("heart.csv")
for col in ["ca", "thal"]:
    heart[col] = pd.to_numeric(heart[col], errors="coerce")
    heart[col] = heart[col].fillna(heart[col].median())
y_heart = (heart["heartdisease"] > 0).astype(int)
tune(*prepare(heart.drop(columns=["heartdisease"]), y_heart), "HEART")
```

For Diabetes, the file looks for `diabetes.csv` and uses the same `tune(*prepare(...))` call with the answer column `Outcome`.

### Step 4: Results from your data

**Logic gates (1 neuron unless stated)**

| Gate | Predicted for (0,0), (0,1), (1,0), (1,1) | Accuracy |
| --- | --- | --- |
| AND | 0, 0, 0, 1 | 100% |
| OR | 0, 1, 1, 1 | 100% |
| NAND | 1, 1, 1, 0 | 100% |
| NOR | 1, 0, 0, 0 | 100% |
| XOR | 0, 0, 0, 0 | 50% (fails) |
| XNOR | 0, 0, 0, 0 | 50% (fails) |
| XOR with a hidden layer of 4 | 0, 1, 1, 0 | 100% |
| XNOR with a hidden layer of 4 | 1, 0, 0, 1 | 100% |

**Iris** (150 flowers; 30 in the test set; 27 experiments)

| Learning rate | Architecture | Epochs | Test accuracy |
| --- | --- | --- | --- |
| 0.1 | (8,) | 30 | 96.7% |
| 0.1 | (8,) | 60 | 96.7% |
| 0.1 | (16, 8) | 30 | 96.7% |
| 0.001 | (8,) | 30 | 76.7% (worst) |

**Heart** (303 patients; 61 in the test set; 27 experiments)

| Learning rate | Architecture | Epochs | Test accuracy |
| --- | --- | --- | --- |
| 0.001 | (16, 8) | 60 | 90.2% (best) |
| 0.01 | (16, 8) | 30 | 88.5% |
| 0.001 | (16, 8) | 100 | 88.5% |
| 0.1 | (32, 16) | 100 | 65.6% (worst) |

**Average accuracy for each setting across all 27 runs**

| Setting | Iris | Heart |
| --- | --- | --- |
| Learning rate 0.1 | 95.2% | 76.0% |
| Learning rate 0.01 | 96.3% | 83.6% |
| Learning rate 0.001 | 88.9% | 86.5% |
| Architecture (8,) | 91.9% | 81.6% |
| Architecture (16, 8) | 93.0% | 84.2% |
| Architecture (32, 16) | 95.6% | 80.3% |
| 30 epochs | 92.2% | 82.2% |
| 60 epochs | 92.6% | 82.7% |
| 100 epochs | 95.6% | 81.2% |

**What this shows (for your write-up):**

- **Learning rate:** On Iris, 0.001 was too slow for 30 epochs (76.7%), while 0.01 and 0.1 learned quickly. On Heart, 0.1 was unstable and clearly worst on average, and the smaller rates did better.
- **Epochs:** Iris kept improving up to 100 epochs. Heart did not: 100 epochs scored slightly below 60, which hints at overfitting.
- **Architecture:** Bigger helped on Iris, but on Heart the big (32, 16) network was the weakest on average. More neurons is not automatically better on small data.

**Two honest cautions.** The test sets are small, so one patient changes Heart accuracy by 1.6 points and one flower changes Iris by 3.3 points. Also, picking the best of 27 runs on the same test set gives a slightly optimistic number; say so if your teacher asks. Your exact numbers can differ a little on your machine.

Diabetes was not tested because the file was not attached. Run it yourself and quote your own numbers.

**What to write for XOR:**

> A single neuron computes `sigmoid(w1*x1 + w2*x2 + b)`, whose decision boundary is a straight line. XOR is not linearly separable: (0,1) and (1,0) are class 1 while (0,0) and (1,1) are class 0, so no single line separates them, and the neuron cannot exceed 3 of 4 correct (we observed 50%). Adding a hidden layer lets the network combine two linear boundaries into a non-linear one, and it then classifies XOR with 100% accuracy.

**What to write for NAND/NOR (h):**

> NAND and NOR are linearly separable, so a single neuron classifies them with 100% accuracy. They are universal gates, since any logic circuit can be built from either one. The inability appears only for non-separable functions such as XOR and XNOR.

## Section II - Find-S and Candidate Elimination

This section teaches a computer to find a **rule** from a few examples. There are no weights and no training loops; it is pure logic.

### Step 1: The concepts

**The story.** Your friend keeps a diary of days and whether she enjoyed her sport. You want the rule behind her enjoyment, such as "sunny and warm days". Finding that rule from the diary is called **concept learning**.

**Attribute.** One fact about a day: Sky, AirTemp, Humidity, Wind, Water, Forecast. Your data has 6 attributes.

**Hypothesis.** A guess at the rule, written as 6 slots, one per attribute. Each slot holds one of three things:

- a specific value, like `Sunny`: the day must have exactly this value
- `?`: any value is fine
- `0`: no value is acceptable

Example: `[Sunny, Warm, ?, Strong, ?, ?]` means "Sky is Sunny AND AirTemp is Warm AND Wind is Strong. The other three do not matter."

**Specific vs general.** More `?` marks means more general (accepts more days). `[?, ?, ?, ?, ?, ?]` accepts every day. `[0, 0, 0, 0, 0, 0]` accepts none.

**Positive and negative examples.** A day where she enjoyed sport (Yes) is positive. A day where she did not (No) is negative.

**Consistent.** A hypothesis is consistent if it gets every example right: Yes for the positives, No for the negatives.

**Version space.** The set of all hypotheses that are consistent with the data.

The three algorithms in your question:

| Algorithm | Idea in one line | Uses No examples? | Result |
| --- | --- | --- | --- |
| Find-S | Start with the most specific rule and generalise only when a Yes day forces it | No, ignores them | One hypothesis |
| List-Then-Eliminate | Write down every possible hypothesis, delete the ones that get an example wrong | Yes | The whole version space |
| Candidate Elimination | Same answer as List-Then-Eliminate, but tracks only two boundaries instead of listing everything | Yes | Boundaries S and G |

**S and G.** S is the most specific hypothesis still consistent. G is the set of the most general ones still consistent. Every consistent hypothesis lies between S and G.

### Step 2: The question in plain words

- **(a)** Run Find-S on the EnjoySport table and report the hypothesis it ends with.
- **(b)** List all possible hypotheses and remove the ones that disagree with the examples (List-Then-Eliminate). I also run Candidate Elimination, the smarter version, and check that both agree.

Your data:

| Sky | AirTemp | Humidity | Wind | Water | Forecast | EnjoySport |
| --- | --- | --- | --- | --- | --- | --- |
| Sunny | Warm | Normal | Strong | Warm | Same | Yes |
| Sunny | Warm | High | Strong | Warm | Same | Yes |
| Rainy | Cold | High | Strong | Warm | Change | No |
| Sunny | Warm | High | Strong | Cool | Change | Yes |

### Step 3: The code, piece by piece

**Piece 1 - load the data and a helper.** `covers` answers: "does this hypothesis say Yes for this day?" A slot passes if it is `?` or matches the day's value, and every slot must pass.

```python
import itertools
import pandas as pd

data = pd.read_csv("enjoysports.txt")
data = data.apply(lambda col: col.str.strip())
attributes = list(data.columns[:-1])
X = data.iloc[:, :-1].values.tolist()
y = [v.lower() == "yes" for v in data.iloc[:, -1]]

def covers(h, x):
    return all(hv == "?" or hv == xv for hv, xv in zip(h, x))
```

**Piece 2 - Find-S.** Start with all `0`. For each Yes day: if a slot is still `0`, copy the day's value; if a slot disagrees with the day, change it to `?`. Find-S skips every No day completely.

```python
def find_s():
    h = ["0"] * len(attributes)
    for x, label in zip(X, y):
        if not label:
            continue
        for i in range(len(h)):
            if h[i] == "0":
                h[i] = x[i]
            elif h[i] != x[i]:
                h[i] = "?"
    return h
```

**Piece 3 - List-Then-Eliminate.** `domain` holds the values seen for each attribute. Each slot can be one of those values or `?`, so `itertools.product` builds all 486 combinations. Then for every example we keep only the hypotheses whose answer matches the label.

```python
domain = [sorted(set(row[i] for row in X)) for i in range(len(attributes))]

def list_then_eliminate():
    choices = [vals + ["?"] for vals in domain]
    version_space = list(itertools.product(*choices))
    for x, label in zip(X, y):
        version_space = [h for h in version_space if covers(h, x) == label]
    return version_space
```

**Piece 4 - Candidate Elimination.** Start with S = all `0` and G = all `?`. A Yes day pushes S up (generalise) and removes G members that miss the day. A No day pushes G down: any G member that wrongly accepts the day is replaced by slightly more specific versions that reject it but still cover S.

```python
def more_general_or_equal(h1, h2):
    return all(a == "?" or a == b or b == "0" for a, b in zip(h1, h2))

def candidate_elimination():
    n = len(attributes)
    S = ["0"] * n
    G = [["?"] * n]
    for x, label in zip(X, y):
        if label:
            G = [g for g in G if covers(g, x)]
            for i in range(n):
                if S[i] == "0":
                    S[i] = x[i]
                elif S[i] != x[i]:
                    S[i] = "?"
        else:
            new_G = []
            for g in G:
                if not covers(g, x):
                    new_G.append(g)
                    continue
                for i in range(n):
                    if g[i] != "?":
                        continue
                    for v in domain[i]:
                        if v == x[i]:
                            continue
                        h = g.copy()
                        h[i] = v
                        if more_general_or_equal(h, S):
                            new_G.append(h)
            uniq = []
            for h in new_G:
                if h not in uniq:
                    uniq.append(h)
            G = [h for h in uniq
                 if not any(o != h and more_general_or_equal(o, h) for o in uniq)]
    return S, G
```

The file `section2_find_s_candidate_elimination.py` also prints every step, which is what you show your teacher.

### Step 4: Results from your data

**Find-S, step by step**

| Step | Day | Label | Hypothesis h afterwards |
| --- | --- | --- | --- |
| Start | none | none | `[0, 0, 0, 0, 0, 0]` |
| 1 | Sunny, Warm, Normal, Strong, Warm, Same | Yes | `[Sunny, Warm, Normal, Strong, Warm, Same]` |
| 2 | Sunny, Warm, High, Strong, Warm, Same | Yes | `[Sunny, Warm, ?, Strong, Warm, Same]` |
| 3 | Rainy, Cold, High, Strong, Warm, Change | No | unchanged (ignored) |
| 4 | Sunny, Warm, High, Strong, Cool, Change | Yes | `[Sunny, Warm, ?, Strong, ?, ?]` |

**Final Find-S answer: `[Sunny, Warm, ?, Strong, ?, ?]`**, meaning she enjoys sport when it is sunny, warm and the wind is strong.

**List-Then-Eliminate.** 486 hypotheses are listed. After example 1: 64 remain. After example 2: 32. After example 3: 28. After example 4: **6 remain**:

- `[Sunny, Warm, ?, Strong, ?, ?]`
- `[Sunny, Warm, ?, ?, ?, ?]`
- `[Sunny, ?, ?, Strong, ?, ?]`
- `[Sunny, ?, ?, ?, ?, ?]`
- `[?, Warm, ?, Strong, ?, ?]`
- `[?, Warm, ?, ?, ?, ?]`

**Candidate Elimination, step by step**

| After example | S (most specific) | G (most general) |
| --- | --- | --- |
| 1 (Yes) | `[Sunny, Warm, Normal, Strong, Warm, Same]` | `[?, ?, ?, ?, ?, ?]` |
| 2 (Yes) | `[Sunny, Warm, ?, Strong, Warm, Same]` | `[?, ?, ?, ?, ?, ?]` |
| 3 (No) | same as above | `[Sunny, ?, ?, ?, ?, ?]`, `[?, Warm, ?, ?, ?, ?]`, `[?, ?, ?, ?, ?, Same]` |
| 4 (Yes) | `[Sunny, Warm, ?, Strong, ?, ?]` | `[Sunny, ?, ?, ?, ?, ?]`, `[?, Warm, ?, ?, ?, ?]` |

The last G member `[?, ?, ?, ?, ?, Same]` was dropped at example 4 because it says No to a Yes day (Forecast was Change).

The check in the code confirms S and both G members sit inside the 6-hypothesis version space, so the two methods agree.

**What to write in your answer:**

> Find-S started from the most specific hypothesis and generalised it using only the positive examples, giving `[Sunny, Warm, ?, Strong, ?, ?]`. List-Then-Eliminate enumerated all 486 hypotheses and eliminated those inconsistent with the 4 examples, leaving a version space of 6. Candidate Elimination reached the same version space with boundaries S = `[Sunny, Warm, ?, Strong, ?, ?]` and G = {`[Sunny, ?, ?, ?, ?, ?]`, `[?, Warm, ?, ?, ?, ?]`}.

**Limits worth mentioning:** Find-S ignores No examples and returns only one hypothesis, so it cannot tell you other rules also fit. List-Then-Eliminate works but explodes in size with more attributes. Candidate Elimination fixes both problems but fails if the data contains noise or a wrong label.

## Section III - Naive Bayes

Naive Bayes is a classifier that works like a detective weighing clues: each clue (a word, a number, a weather fact) nudges the odds towards one answer, and the answer with the highest final odds wins.

### Step 1: The concepts

**Probability.** How likely something is, from 0 (impossible) to 1 (certain). `P(Sports)` means the chance that a sentence is about sports.

**Conditional probability.** `P(A | B)` means the chance of A *given that* B is true. Example: `P(spam | email contains "lottery")`.

**Bayes' theorem.** It flips a conditional probability around so we can work out what we want from what we can count:

```latex
P(class \mid clues) = \frac{P(clues \mid class) \times P(class)}{P(clues)}
```

| Term | Name | Plain meaning | How we get it |
| --- | --- | --- | --- |
| P(class) | Prior | How common the class is before seeing any clue | Count: 25 Sports sentences out of 100 = 0.25 |
| P(clues given class) | Likelihood | How often these clues appear inside that class | Count within the class |
| P(class given clues) | Posterior | Our final belief after seeing the clues | The answer we want |

**Why "Naive".** With many clues we would need `P(clue1, clue2, clue3 | class)`, which is hard to count. Naive Bayes *assumes* the clues are independent once the class is known, so we simply **multiply** the single-clue probabilities:

```latex
P(class \mid clues) \propto P(class) \times P(clue_1 \mid class) \times P(clue_2 \mid class) \times \dots
```

That assumption is rarely perfectly true (words in a sentence are related), which is why it is called naive, yet it works surprisingly well.

**Maximum posterior (the "optimal" choice).** Work out the score for every class and pick the highest. We can ignore the bottom of the fraction, `P(clues)`, because it is the same for every class. A classifier that always picks the class with the highest posterior is called the **Bayes optimal classifier**: if the probabilities were known exactly, no other classifier would make fewer mistakes. Naive Bayes is the practical version, with probabilities estimated from data.

**Laplace smoothing.** If a word never appeared in a class, its probability would be 0, and multiplying by 0 wipes out the whole score. Adding 1 to every count fixes this.

**Logs.** Multiplying hundreds of tiny numbers underflows to 0 on a computer. Taking logs turns the multiplication into addition and avoids that.

**Three flavours, one for each type of data:**

| Flavour | Data type | How the likelihood is found | Used in |
| --- | --- | --- | --- |
| Multinomial | Word counts in text | Share of the class's words that are this word | Question 1 |
| Gaussian | Continuous numbers | Assume a bell curve per class (its mean and spread) | Question 2 |
| Categorical | Named categories | Share of the class's rows with this category | Question 3 |

### Step 2: The questions in plain words

1. **Multinomial Naive Bayes.** Teach the computer to read a sentence and say whether it is Technology, Sports, Politics or Entertainment, using word counts and Bayes' theorem. Data: 100 sentences, 25 per topic.
2. **Naive Bayes optimal classifier.** Predict Pass or Fail from four numbers (attendance, study hours, previous marks, assignment completion) by picking the class with the highest posterior.
3. **Naive Bayes on Weather.csv.** Encode the text categories as numbers, calculate the posterior for each class step by step, and predict by maximum posterior.

For 1 and 2 the code builds the classifier **from scratch** (so you can see Bayes' theorem working) and then checks it against scikit-learn's version. They gave identical predictions.

### Step 3: The code, piece by piece

**Question 1, piece 1 - turn sentences into numbers.** `CountVectorizer` builds a vocabulary of all words and turns each sentence into a row counting how many times each word appears. 80 sentences train the model and 20 test it.

```python
vec = CountVectorizer(lowercase=True)
X_tr = vec.fit_transform(X_text_tr).toarray()
X_te = vec.transform(X_text_te).toarray()
```

**Question 1, piece 2 - the classifier.** `fit` counts. For each class it stores `log P(class)` and, for every word, `log P(word | class)` with Laplace smoothing (`+ alpha`). `log_posteriors` adds the class's log prior to the sum of the log likelihoods of the words in the sentence (`X @ self.log_like[c]` multiplies the counts by the log probabilities and adds them up). `predict` picks the largest.

```python
class MyMultinomialNB:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        self.classes = np.unique(y)
        V = X.shape[1]
        self.log_prior, self.log_like = {}, {}
        for c in self.classes:
            Xc = X[y == c]
            self.log_prior[c] = np.log(len(Xc) / len(X))
            word_counts = Xc.sum(axis=0) + self.alpha
            self.log_like[c] = np.log(word_counts / word_counts.sum())
        return self

    def log_posteriors(self, X):
        return np.column_stack([self.log_prior[c] + X @ self.log_like[c]
                                for c in self.classes])

    def predict(self, X):
        return self.classes[np.argmax(self.log_posteriors(X), axis=1)]
```

**Question 2 - Gaussian version for numbers.** For numbers we cannot count word frequencies, so inside each class we record each column's average and spread and assume a bell curve. The likelihood of a value is the height of that curve at that value:

```latex
P(x \mid class) = \frac{1}{\sqrt{2\pi\sigma^2}} \; e^{-\frac{(x-\mu)^2}{2\sigma^2}}
```

```python
class MyGaussianNB:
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

    def predict(self, X):
        return self.classes[np.argmax(self.log_posteriors(X), axis=1)]
```

`mean` and `var` are the average and spread (squared) of each column per class; `1e-9` stops a division by zero. The line with `ll` is the log of the bell-curve formula above.

**Question 3 - Weather, step by step.** Each text column is encoded to numbers with `LabelEncoder`. "Training" is just counting. `likelihood` counts how often a value appears within a class (+1 for Laplace smoothing, and the bottom is the class's row count plus the number of possible values). `posteriors` multiplies the prior by every likelihood, then divides by the total so the scores add to 1.

```python
features = list(df.columns[:-1])
encoders = {}
enc = df.copy()
for col in df.columns:
    encoders[col] = LabelEncoder().fit(df[col])
    enc[col] = encoders[col].transform(df[col])
X = enc.drop(columns=["Play"]).values
y = enc["Play"].values
n_values = [len(encoders[f].classes_) for f in features]

classes = np.unique(y)
prior = {c: np.mean(y == c) for c in classes}

def likelihood(i, v, c):
    Xc = X[y == c]
    return ((Xc[:, i] == v).sum() + 1) / (len(Xc) + n_values[i])

def posteriors(row):
    score = {c: prior[c] * np.prod([likelihood(i, v, c) for i, v in enumerate(row)])
             for c in classes}
    total = sum(score.values())
    return {c: s / total for c, s in score.items()}, score
```

The file also prints every probability for the new day, so you can copy the working into your answer.

### Step 4: Results from your data

**Question 1 - text classification.** The vocabulary has 391 words. On the 20 test sentences the from-scratch model scored **75% accuracy**, and scikit-learn's `MultinomialNB` gave identical predictions.

| Topic | Precision | Recall |
| --- | --- | --- |
| Entertainment | 0.56 | 1.00 |
| Politics | 1.00 | 0.80 |
| Sports | 0.75 | 0.60 |
| Technology | 1.00 | 0.60 |

*Precision*: of the sentences labelled this topic, how many were right. *Recall*: of the real sentences of this topic, how many were found.

New sentences:

| Sentence | Predicted | Confidence |
| --- | --- | --- |
| The team won the cricket match by five wickets | Sports | 100% |
| The government announced new election rules | Politics | 91% |
| The singer released a new album and a film song | Entertainment | 93% |
| The new phone has a fast processor and smart software | Politics (wrong, should be Technology) | Politics 33%, Entertainment 30%, Technology 24% |

The last one is wrong because the model has only 80 training sentences: the words "phone" and "fast" never appear in the data, and "new" appears across all four topics. The low confidence (33% for the winner) shows the model was unsure. This is a good point to mention in your viva: small data limits accuracy. Adding `stop_words="english"` to `CountVectorizer` often helps a little, but results change with the random split.

**Question 2 - student performance.** Priors are 0.5 Fail and 0.5 Pass. On 20 test students the accuracy is **95%**; one Fail student was predicted as Pass.

|  | Predicted Fail | Predicted Pass |
| --- | --- | --- |
| Actual Fail | 9 | 1 |
| Actual Pass | 0 | 10 |

New students: attendance 85, study 3.5 h, previous marks 70, assignments 88 gives **Pass** (posterior 1.000). Attendance 55, study 1 h, marks 40, assignments 45 gives **Fail** (posterior 1.000). Predictions match scikit-learn's `GaussianNB`.

**Question 3 - Weather.** For the new day Sunny, Cool, High, Strong:

|  | Play = No | Play = Yes |
| --- | --- | --- |
| Prior | 0.3571 | 0.6429 |
| P(Outlook=Sunny given class) | 0.5000 | 0.2500 |
| P(Temperature=Cool given class) | 0.2500 | 0.3333 |
| P(Humidity=High given class) | 0.7143 | 0.3636 |
| P(Wind=Strong given class) | 0.5714 | 0.3636 |
| Score (all multiplied) | 0.018222 | 0.007084 |
| **Posterior** | **0.7201** | 0.2799 |

**Prediction: No** (the highest posterior). On all 14 rows the classifier gets 13 right (92.9%), and its posterior matches scikit-learn's `CategoricalNB` exactly.

**What to write in your answer:**

> Naive Bayes applies Bayes' theorem with the assumption that features are independent given the class. For each class we compute P(class) times the product of P(feature | class), and predict the class with the maximum posterior. Multinomial NB handles word counts, Gaussian NB handles continuous values using a normal distribution, and Categorical NB handles discrete categories. Laplace smoothing prevents zero probabilities.

## Section IV - Random Forest

A random forest is a crowd of decision trees that vote. One tree can be wrong; a hundred slightly different trees rarely are all wrong in the same way.

### Step 1: The concepts

**Decision tree.** A flowchart of yes/no questions, like the game of 20 questions. For customers it might ask: "Is spending score above 60?" If yes, "Is income below 50000?" and so on, until it reaches an answer at the bottom (a *leaf*): Purchase = Yes or No.

**The problem with one tree.** It can learn the training data too exactly (memorise it) and then fail on new data. Small changes in the data can give a very different tree.

**Random forest = many trees + voting.** Two kinds of randomness make the trees different from each other:

1. Each tree learns from a **random sample of the rows** (chosen with repeats).
2. At each question, a tree may only look at a **random subset of the columns**.

To predict, every tree votes and the **majority wins**. Because the trees make different mistakes, the mistakes cancel out. This is called the "wisdom of the crowd".

**`n_estimators`.** The number of trees. We use 100.

**Feature importance.** The forest can tell you which columns it relied on most.

**One-hot encoding (`get_dummies`).** Scikit-learn needs numbers. A text column like Gender becomes one 0/1 column per value:

| Gender | Gender\_Female | Gender\_Male |
| --- | --- | --- |
| Female | 1 | 0 |
| Male | 0 | 1 |

**Ways to measure a classifier**

| Measure | Plain meaning |
| --- | --- |
| Accuracy | Share of all predictions that were right |
| Confusion matrix | A grid: rows = real answer, columns = predicted answer. The diagonal is correct, everything else is a mistake |
| Precision | When it says "Yes", how often is it right? |
| Recall | Of all real "Yes" cases, how many did it find? |
| F1-score | One number combining precision and recall |
| Classification report | Precision, recall and F1 for every class in one table |

**MNIST.** A famous set of 70,000 pictures of handwritten digits 0 to 9. Each picture is 28 x 28 pixels, so it is flattened into 784 numbers (0 = black, 255 = white). We divide by 255 so every number sits between 0 and 1.

### Step 2: The questions in plain words

1. **MNIST.** Train a forest to recognise handwritten digits and report accuracy, confusion matrix and report.
2. **Mental health data.** Train a forest to predict `Mental_Health` (Yes/No) from age, gender, occupation, sleep hours, work stress and family history.
3. **Customer purchase data.** Follow the 9 steps in your question: load the CSV with Pandas, preprocess the categorical columns, split into train and test, create a `RandomForestClassifier`, train it, predict on the test set, show accuracy, the confusion matrix and the classification report, then predict for the 5 new customers.

### Step 3: The code, piece by piece

**Piece 1 - a helper that prints all three measures.**

```python
def evaluate(name, y_true, y_pred):
    print(f"{name} accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(confusion_matrix(y_true, y_pred))
    print("Classification report:")
    print(classification_report(y_true, y_pred, zero_division=0))
```

**Piece 2 - MNIST.** `mnist.load_data()` downloads 60,000 training and 10,000 test pictures. `reshape(len(X), -1)` flattens each 28 x 28 picture into 784 numbers. `n_jobs=-1` uses all your CPU cores, since 100 trees on 60,000 pictures takes a while.

```python
from tensorflow.keras.datasets import mnist
(X_tr, y_tr), (X_te, y_te) = mnist.load_data()
X_tr = X_tr.reshape(len(X_tr), -1) / 255.0
X_te = X_te.reshape(len(X_te), -1) / 255.0

rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_tr, y_tr)
pred = rf.predict(X_te)
evaluate("MNIST", y_te, pred)
```

If there is no internet, the file falls back to scikit-learn's small built-in digits set (8 x 8 pictures) so that it still runs.

**Piece 3 - Mental health.** `get_dummies` converts the text columns. The data has only 8 rows, so we keep 25% (2 rows) for testing. `stratify=y` makes sure both a Yes and a No land in the test part.

```python
df = pd.read_csv("RF_MentalHealthdata.csv")
X = pd.get_dummies(df.drop(columns=["Mental_Health"]))
y = df["Mental_Health"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25,
                                          random_state=42, stratify=y)
rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_tr, y_tr)
evaluate("Mental health", y_te, rf.predict(X_te))
```

**Piece 4 - Customer purchase.** The steps follow the order in your question. The important line is `reindex`: the new customers must have exactly the same columns, in the same order, as the training data, so any missing dummy column is filled with 0.

```python
df = pd.read_csv("CustomerPurchase.csv")
X = pd.get_dummies(df.drop(columns=["Purchase"]),
                   columns=["Gender", "Membership_Type"])
y = df["Purchase"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25,
                                          random_state=42, stratify=y)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_tr, y_tr)
evaluate("Customer purchase", y_te, rf.predict(X_te))

test_data = pd.DataFrame([
    [26, "Female", 5000, 85, "Basic"],
    [38, "Male", 7000, 35, "Premium"],
    [32, "Female", 35000, 78, "Gold"],
    [48, "Male", 65000, 20, "Premium"],
    [23, "Male", 18000, 65, "Basic"]
], columns=["Age", "Gender", "Annual_Income", "Spending_Score", "Membership_Type"])

test_enc = pd.get_dummies(test_data, columns=["Gender", "Membership_Type"])
test_enc = test_enc.reindex(columns=X.columns, fill_value=0)

out = test_data.copy()
out["Predicted_Purchase"] = rf.predict(test_enc)
```

### Step 4: Results from your data

**MNIST.** I could not download real MNIST where I tested, so the run used the small 8 x 8 digits fallback: **96.1% accuracy** on 360 test pictures. On your computer the real MNIST (28 x 28) downloads automatically, and a random forest on it usually scores around 96 to 97%. Quote your own number after running it.

**Mental health.** Accuracy 100% on the 2 test rows, with 1 Yes and 1 No both correct. With only 8 rows in the file this number means very little; your teacher is checking the steps, not the score. The columns the forest used most:

| Column | Importance |
| --- | --- |
| Work\_Stress\_Low | 0.219 |
| Age | 0.156 |
| Sleep\_Hours | 0.146 |
| Family\_History\_No | 0.146 |
| Work\_Stress\_High | 0.135 |

An example new person (26, Female, Student, 5 hours sleep, High stress, Family history Yes) is predicted **Yes**. I chose that example; the question does not give one.

**Customer purchase.** Accuracy 100% on the 2 test rows (1 Yes, 1 No, both correct), again a very small test. The predictions for the 5 customers given in your question:

| Age | Gender | Annual income | Spending score | Membership | Predicted purchase |
| --- | --- | --- | --- | --- | --- |
| 26 | Female | 5000 | 85 | Basic | Yes |
| 38 | Male | 7000 | 35 | Premium | No |
| 32 | Female | 35000 | 78 | Gold | Yes |
| 48 | Male | 65000 | 20 | Premium | No |
| 23 | Male | 18000 | 65 | Basic | Yes |

The pattern in your data is that customers with a high spending score buy and those with a low score do not, and the forest picked that up.

**What to write in your answer:**

> A random forest builds many decision trees on random samples of the rows and random subsets of the columns, and predicts by majority vote. This reduces the overfitting of a single tree. Categorical columns were converted to numbers with one-hot encoding, the data was split into training and test sets, the model was trained with 100 trees, and its performance was measured using accuracy, the confusion matrix and the classification report (precision, recall, F1).

## Section V - k-Nearest Neighbours (k-NN)

k-NN is the simplest classifier: to label a new item, look at the k most similar items you already know and take a vote. It follows the saying "tell me who your neighbours are and I will tell you who you are".

### Step 1: The concepts

**The idea.** Imagine a map where every known item is a dot, coloured by its class. A new dot appears. Find the k dots closest to it. Whichever colour is most common among those k wins.

**No training.** k-NN does not learn weights. It just stores the data and does all the work when you ask for a prediction, which is why it is called a *lazy learner*.

**Distance.** "Closest" needs a measurement. We use the straight-line (Euclidean) distance. For two columns, between a known point (a1, a2) and a new point (b1, b2):

```latex
d = \sqrt{(a_1 - b_1)^2 + (a_2 - b_2)^2}
```

**k.** The number of neighbours that vote.

| k | Effect |
| --- | --- |
| Very small (1) | Follows every odd point; noisy, can be fooled by one outlier |
| Very large | Votes get blurry; the answer drifts towards the most common class overall |
| Odd number (3, 5) | Avoids ties when there are 2 classes |

**The four steps, by hand:**

1. Calculate the distance from the new point to every known point.
2. Sort the distances from smallest to largest.
3. Take the first k points.
4. Count their classes; the majority is the answer.

**Scaling.** If one column has big numbers (Age: 20 to 70) and another small ones (BMI: 23 to 43), the big one dominates the distance. For real datasets we scale the columns first. Your textbook-style questions (1, 2 and 4) use the raw numbers, as exam answers normally do.

**Choosing k with cross-validation.** Split the training data into 5 parts, train on 4 and test on 1, rotate so every part is the test once, and average the 5 scores. The k with the best average is chosen, without touching the real test set.

### Step 2: The questions in plain words

1. **Sugar from BMI and Age, k = 3.** Use the 10 patients in your paper (the letter "O" in the Sugar column is 0). Predict Sugar for a new patient. *Your paper gives no new patient, so I used BMI 32, Age 48. Replace it with the one your teacher gives.*
2. **Brightness and Saturation.** Using the 7 coloured points, decide whether (Brightness 20, Saturation 35) is Red or Blue. *No k is given; I used k = 3.*
3. **Iris.** Apply k-NN to the iris data and report how well it does.
4. **Student Pass/Fail.** Build k-NN on `StudentResult.csv` (study hours, sleep hours) and predict the 4 test students given in your paper. *I used k = 3.*

### Step 3: The code, piece by piece

**Piece 1 - k-NN by hand.** This function does the four steps and prints the sorted distance table, which is the working you show in an exam. `dist` is the formula above for every known point at once. `np.argsort` sorts, `iloc[:k]` takes the k nearest, and `Counter` counts the votes.

```python
def knn_explain(train_X, train_y, query, k, feature_names):
    train_X = np.array(train_X, dtype=float)
    query = np.array(query, dtype=float)
    dist = np.sqrt(((train_X - query) ** 2).sum(axis=1))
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
```

**Pieces 2 and 3 - questions 1 and 2.** Just the data and a call to the function.

```python
# Question 1
data = pd.DataFrame({
    "BMI":   [33.6, 26.6, 23.4, 43.1, 35.3, 35.9, 36.7, 25.7, 23.3, 31],
    "Age":   [50,   30,   40,   67,   23,   67,   45,   46,   29,   56],
    "Sugar": [1,    0,    0,    0,    1,    1,    1,    0,    0,    1],
})
new_patient = [32.0, 48.0]
knn_explain(data[["BMI", "Age"]].values, data["Sugar"].values, new_patient, 3, ["BMI", "Age"])

# Question 2
X = [[40, 20], [50, 50], [60, 90], [10, 25], [70, 70], [60, 10], [25, 80]]
y = ["Red", "Blue", "Blue", "Red", "Blue", "Red", "Blue"]
knn_explain(X, y, [20, 35], 3, ["Brightness", "Saturation"])
```

**Piece 4 - Iris.** Split 80/20, scale, try odd k values from 1 to 15 with 5-fold cross-validation on the training part, then test the best k on the held-out 20%. `KNeighborsClassifier` is scikit-learn's ready-made k-NN.

```python
df = pd.read_csv("iris.csv")
X, y = df.drop(columns=["species"]).values, df["species"].values
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

sc = StandardScaler().fit(X_tr)
X_tr_s, X_te_s = sc.transform(X_tr), sc.transform(X_te)

for k in range(1, 16, 2):
    score = cross_val_score(KNeighborsClassifier(n_neighbors=k), X_tr_s, y_tr, cv=5).mean()

knn = KNeighborsClassifier(n_neighbors=best_k).fit(X_tr_s, y_tr)
pred = knn.predict(X_te_s)
```

(The file keeps the best score in `best_k` inside that loop and prints the confusion matrix and classification report afterwards.)

**Piece 5 - StudentResult.** Train on all 12 students and predict the 4 given test students.

```python
df = pd.read_csv("StudentResult.csv")
X, y = df[["Study_Hours", "Sleep_Hours"]].values, df["Result"].values
knn = KNeighborsClassifier(n_neighbors=3).fit(X, y)

test = pd.DataFrame([[5, 6], [8, 8], [2, 5], [7, 7]], columns=["Study_Hours", "Sleep_Hours"])
test["Predicted_Result"] = knn.predict(test.values)
```

### Step 4: Results from your data

**Question 1 - new patient BMI 32, Age 48.** The nearest 3 of the 10 patients:

| Rank | BMI | Age | Sugar | Distance |
| --- | --- | --- | --- | --- |
| 1 | 33.6 | 50 | 1 | 2.561 |
| 2 | 36.7 | 45 | 1 | 5.576 |
| 3 | 25.7 | 46 | 0 | 6.610 |

Example working for rank 1: the square root of (33.6 - 32)^2 + (50 - 48)^2 = the square root of 2.56 + 4 = 2.561. The votes are two 1s and one 0, so **Sugar = 1**. Scaling the columns first gives the same answer.

**Question 2 - point (Brightness 20, Saturation 35).** All distances, sorted:

| Rank | Brightness | Saturation | Class | Distance |
| --- | --- | --- | --- | --- |
| 1 | 10 | 25 | Red | 14.142 |
| 2 | 40 | 20 | Red | 25.000 |
| 3 | 50 | 50 | Blue | 33.541 |
| 4 | 25 | 80 | Blue | 45.277 |
| 5 | 60 | 10 | Red | 47.170 |
| 6 | 70 | 70 | Blue | 61.033 |
| 7 | 60 | 90 | Blue | 68.007 |

Example working for rank 2: the square root of (20 - 40)^2 + (35 - 20)^2 = the square root of 400 + 225 = 25. The 3 nearest are Red, Red, Blue, so the answer is **Red**. (k = 1 and k = 5 also give Red.)

**Question 3 - Iris.** Cross-validation accuracy for each k on the training data:

| k | 1 | 3 | 5 | 7 | 9 | 11 | 13 | 15 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Accuracy | 94.2% | 95.8% | **96.7%** | 95.8% | 95.8% | 95.8% | 95.0% | 95.0% |

The best is k = 5. On the 30 test flowers the accuracy is **93.3%**: all 10 setosa and all 10 versicolor are right, and 2 of 10 virginica were mistaken for versicolor (these two species overlap the most). A new flower (6.0, 2.9, 4.5, 1.5) is predicted **versicolor**.

**Question 4 - StudentResult, k = 3.**

| Study hours | Sleep hours | Predicted result |
| --- | --- | --- |
| 5 | 6 | Pass |
| 8 | 8 | Pass |
| 2 | 5 | Fail |
| 7 | 7 | Pass |

Working for (5, 6): the three nearest students are (5, 7) Pass at distance 1.000, (4, 5) Fail at 1.414 and (6, 7) Pass at 1.414. Two Pass votes against one Fail gives **Pass**.

**What to write in your answer:**

> k-NN classifies a new point by finding the k nearest training points using Euclidean distance and taking a majority vote of their classes. It has no training phase, and its result depends on the choice of k and on feature scaling. k was chosen as 3 for the worked questions and as 5 for Iris using 5-fold cross-validation.

## Viva cheat-sheet

One-line answers to the questions most likely to be asked.

| Topic | Question | Short answer |
| --- | --- | --- |
| Neural network | What is an epoch? | One full pass through the training data |
| Neural network | What is a learning rate? | How big each weight adjustment is; too big overshoots, too small is slow |
| Neural network | Why scale the features? | So large-valued columns do not dominate the learning |
| Neural network | Why does XOR fail on one neuron? | It is not linearly separable; one neuron draws only one straight line |
| Neural network | How is XOR fixed? | Add a hidden layer |
| Neural network | Sigmoid vs softmax? | Sigmoid gives one probability (yes/no); softmax gives one per class, adding to 1 |
| Neural network | What is overfitting? | High training accuracy but lower test accuracy because the model memorised the data |
| Find-S | What does it ignore? | Negative examples |
| Find-S | What does it return? | The most specific hypothesis consistent with the positive examples |
| Candidate Elimination | What are S and G? | The most specific and the most general boundaries of the version space |
| Candidate Elimination | What is the version space? | All hypotheses consistent with the training data |
| Naive Bayes | What is Bayes' theorem? | Posterior = likelihood x prior / evidence |
| Naive Bayes | Why "naive"? | It assumes features are independent given the class |
| Naive Bayes | What is Laplace smoothing? | Adding 1 to every count so no probability is zero |
| Naive Bayes | When is Gaussian NB used? | For continuous numeric features |
| Random forest | How does it predict? | Many trees built on random rows and columns vote; the majority wins |
| Random forest | Why better than one tree? | Different trees make different mistakes, so the vote cancels them and reduces overfitting |
| Random forest | What does `n_estimators` mean? | Number of trees |
| Evaluation | What does a confusion matrix show? | Real classes against predicted classes; the diagonal is correct |
| Evaluation | Precision vs recall? | Precision: how many predicted Yes were right. Recall: how many real Yes were found |
| k-NN | How does it classify? | Majority class among the k nearest training points |
| k-NN | Why is it "lazy"? | It does no training; the work happens at prediction time |
| k-NN | Effect of k? | Small k is noisy; large k is blurry; odd k avoids ties |
| k-NN | Why scale the features? | Otherwise the column with larger numbers controls the distance |
