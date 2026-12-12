# **SECTION I — NEURAL NETWORKS**

We'll now start the actual practical preparation, following your PDF exactly.

**Before starting:** Open Google Colab at [Google Colab](https://colab.research.google.com/?utm_source=chatgpt.com). Create a new notebook for each practical. Upload the relevant CSV files when required.

Install the libraries once:

```
!pip install numpy pandas scikit-learn tensorflow
```

## **Practical 1 — A) AND Classifier**

### **Exact question from PDF**

> Design and implement a neural network that acts as a AND classifier for binary input.&#x20;
>
> All Pract Assignments ML.pdf

### **1. Concept: What is a Neural Network?**

A Neural Network is a Machine Learning model that learns patterns from input data and produces predictions.

It consists of interconnected artificial neurons.

For this practical, we use the simplest neural network: a **Single Neuron (Perceptron)**.

Think of a neuron as a calculator:

1. Accepts inputs.
2. Multiplies inputs by weights.
3. Adds bias.
4. Applies an activation function.
5. Produces output.

[Exploring the Power of Neural Networks | by Vibhuraj | Medium](https://images.openai.com/static-rsc-4/IYRhkAe8UB-2YJHOVyllZXz2i2JNG2ahmfizXFqaND_WSnq_ik78rhq1o9hPOLWsjO83LzfTSQUm4YzOyxB97P64eZM2U1lDXv9XGPvEtDFzaT8JQQQzTTiCKJrJJuPJleUgoMGTcqJuoV0aellkf84vucAKn64bRvkS7HKbeZM?purpose=inline)

[medium.com](https://medium.com/%40vibhuraj2002/exploring-the-power-of-neural-networks-920b859302c0?utm_source=chatgpt.com)

### **2. Concept: What is an AND gate?**

An AND gate produces 1 only when both inputs are 1.

| Input A | Input B | Expected output |
| ------- | ------- | --------------- |
| 0       | 0       | 0               |
| 0       | 1       | 0               |
| 1       | 0       | 0               |
| 1       | 1       | 1               |

Examples:

- 0 = OFF / False
- 1 = ON / True

### **3. Our approach**

We'll use this formula:

\\[ z=x_1w_1+x_2w_2+b \\]

Where:

- \\(x_1,x_2\\): inputs
- \\(w_1,w_2\\): weights
- \\(b\\): bias
- \\(z\\): weighted sum

Choose:

- \\(w_1=1\\)
- \\(w_2=1\\)
- \\(b=-1.5\\)

Activation function:

\\[ f(z)= \begin{cases} 1 & z\geq0\\\ 0 & z<0 \end{cases} \\]

### **4. Complete code**

```
import numpy as np# Step 1: Input dataX = np.array([    [0, 0],    [0, 1],    [1, 0],    [1, 1]])# Step 2: Expected outputy = np.array([0, 0, 0, 1])# Step 3: Initialize weights and biasweights = np.array([1, 1])bias = -1.5# Step 4: Activation functiondef activation(z):    if z >= 0:        return 1    else:        return 0# Step 5: Predictprint("AND Gate")print("A  B  Expected  Predicted")for inputs, expected in zip(X, y):    z = np.dot(inputs, weights) + bias    predicted = activation(z)    print(inputs[0], inputs[1],
```

### **5. Understand the code**

| Code           | What and why?                                         |
| -------------- | ----------------------------------------------------- |
| `import numpy` | Numerical calculations                                |
| `X`            | Stores four possible input combinations               |
| `y`            | Stores correct AND outputs                            |
| `weights`      | Importance given to each input                        |
| `bias`         | Adjusts the neuron's decision                         |
| `activation()` | Converts the calculated value into 0 or 1             |
| `np.dot()`     | Multiplies inputs by weights and adds the products    |
| `zip()`        | Iterates through inputs and expected outputs together |

Let's manually calculate one example:

For input `[1, 1]`:

\\[ z=(1\times1)+(1\times1)-1.5 \\]

\\[ z=0.5 \\]

Since 0.5 is greater than zero, output = 1.

### **6. Expected output**

```
AND Gate
A  B  Expected  Predicted
0  0  0         0
0  1  0         0
1  0  0         0
1  1  1         1
```

Practical completed

### **7. Viva questions**

**Q1. What is a perceptron?**

The simplest artificial neural network consisting of an input layer and an output neuron.

**Q2. What are weights?**

Weights determine the importance of inputs.

**Q3. What is bias?**

Bias helps adjust the decision boundary of a neuron.

**Q4. What is an activation function?**

A function that determines the output of a neuron.

**Q5. Why use a step activation function?**

Because the AND gate produces binary outputs: 0 or 1.

## **Practical 2 — B) OR Classifier**

### **Exact question from PDF**

> Design and implement a neural network that acts as a OR classifier for binary input.&#x20;
>
> All Pract Assignments ML.pdf

### **1. Concept: What is OR?**

An OR gate produces 1 if at least one input is 1.

For example:

An alarm activates if either the smoke sensor OR the heat sensor detects danger.

| A   | B   | OR output |
| --- | --- | --------- |
| 0   | 0   | 0         |
| 0   | 1   | 1         |
| 1   | 0   | 1         |
| 1   | 1   | 1         |

### **2. Approach**

We use the same perceptron formula:

\\[ z=x_1w_1+x_2w_2+b \\]

Choose:

- Weight 1 = 1
- Weight 2 = 1
- Bias = -0.5

### **3. Complete code**

```
import numpy as np# Input combinationsX = np.array([    [0, 0],    [0, 1],    [1, 0],    [1, 1]])# Expected OR outputsy = np.array([0, 1, 1, 1])# Weights and biasweights = np.array([1, 1])bias = -0.5# Activation functiondef activation(z):    return 1 if z >= 0 else 0# Predictionprint("OR Gate")print("A  B  Expected  Predicted")for inputs, expected in zip(X, y):    z = np.dot(inputs, weights) + bias    predicted = activation(z)    print(inputs[0], inputs[1],          expected, predicted)
```

### **4. Code explanation**

The code is almost identical to AND.

Only two things change:

```
y = np.array([0, 1, 1, 1])
```

This is the OR truth table.

```
bias = -0.5
```

This makes the neuron produce 1 when at least one input is 1.

For input `[0,1]`:

\\[ z=0+1-0.5=0.5 \\]

Output = 1.

### **5. Expected output**

```
OR Gate
A  B  Expected  Predicted
0  0  0         0
0  1  1         1
1  0  1         1
1  1  1         1
```

### **6. Viva questions**

1. What is OR gate? A gate that produces 1 when at least one input is 1.
2. Can a single perceptron implement OR? Yes.
3. What is the difference between AND and OR? AND requires both inputs to be 1, whereas OR requires at least one.
4. What is a binary input? An input that has only two possible values, 0 or 1.

## **Practical 3 — D) XOR Classifier**

### **Exact question from PDF**

> Design and implement a neural network that acts as a XOR classifier for binary input, Comment on the inability of this NN to classify the i/p data.&#x20;
>
> All Pract Assignments ML.pdf

### **1. Concept: What is XOR?**

XOR means Exclusive OR.

It produces 1 only when the two inputs are different.

| A   | B   | XOR output |
| --- | --- | ---------- |
| 0   | 0   | 0          |
| 0   | 1   | 1          |
| 1   | 0   | 1          |
| 1   | 1   | 0          |

### **2. Why is XOR special?**

Let's compare:

- AND can be classified using a single perceptron.
- OR can be classified using a single perceptron.
- XOR cannot be classified using a single perceptron.

Why?

Because XOR data is **not linearly separable**.

Linear separability means we can draw one straight line that separates two classes.

[Multilayer Perceptrons: Architecture, Forward Pass & PyTorch - Interactive | Michael Brenndoerfer | Michael Brenndoerfer](https://images.openai.com/static-rsc-4/czYQrL48JGJK1r4HmnFF71Kbqs6wUlg5PzE0anl2yJZH0wlwG9p6aGQFMLOAHkjSuoGdnxRp_0SzUv8Gn2qVMjA-KrYSEzZEx410PG6mrxhUSPjI5fvNF3XduTXe-ICJ6c2B03NSIUTLxU2PRlLwcvOuMzbWU0bbWLrNKu0rSus?purpose=inline)

[mbrenndoerfer.com](https://mbrenndoerfer.com/writing/multilayer-perceptrons-neural-networks?utm_source=chatgpt.com)

For XOR:

- Class 0: (0,0), (1,1)
- Class 1: (0,1), (1,0)

No single straight line can separate these two groups.

### **3. Approach**

We'll first demonstrate the limitation using a single-layer Perceptron.

Then we'll solve XOR using a Multi-Layer Perceptron (MLP).

### **4. Code — Single-layer Perceptron**

```
import numpy as npfrom sklearn.linear_model import Perceptron# XOR inputsX = np.array([    [0, 0],    [0, 1],    [1, 0],    [1, 1]])# Expected outputsy = np.array([0, 1, 1, 0])# Create single-layer perceptronmodel = Perceptron(    max_iter=1000,    tol=None,    random_state=42)# Train modelmodel.fit(X, y)# Predictionspredictions = model.predict(X)print("Expected:", y)print("Predicted:", predictions)print("Accuracy:", model.score(X, y))
```

The exact accuracy can depend on initialization and training. It cannot reach 100% on this XOR dataset with a single linear decision boundary.

### **5. Code — Solve XOR using MLP**

```
import numpy as npfrom sklearn.neural_network import MLPClassifierX = np.array([    [0, 0],    [0, 1],    [1, 0],    [1, 1]])y = np.array([0, 1, 1, 0])# Multi-layer perceptronmodel = MLPClassifier(    hidden_layer_sizes=(4,),    activation='tanh',    solver='lbfgs',    max_iter=5000,    random_state=42)# Trainmodel.fit(X, y)# Predictpredictions = model.predict(X)print("Expected:", y)print("Predicted:", predictions)print("Accuracy:", model.score(X, y))
```

### **6. Understand the difference**

| Single-layer             | Multi-layer                    |
| ------------------------ | ------------------------------ |
| No hidden layer          | Has hidden layer               |
| Linear decision boundary | Can learn nonlinear boundaries |
| Cannot solve XOR         | Can solve XOR                  |
| Simple architecture      | More powerful architecture     |

### **7. Viva questions**

**Q1. Why does a single perceptron fail for XOR?**

Because XOR is not linearly separable.

**Q2. What is MLP?**

Multi-Layer Perceptron, a neural network with one or more hidden layers.

**Q3. What is a hidden layer?**

A layer between input and output layers that learns intermediate patterns.

**Q4. How can XOR be solved?**

Using a multilayer neural network with nonlinear activation functions.

# **Practical 4 — E) Iris Dataset Classification**

### **Exact question from PDF**

> Design and implement a sequential, dense neural network that acts as a classifier for the Iris dataset, tune your neural network with different hyperparameter values for learning rate, architecture and epochs.&#x20;
>
> All Pract Assignments ML.pdf

## **1. Concept: What is the Iris dataset?**

So far, we classified simple logic gates. Now we'll classify real-world data.

The Iris dataset contains measurements of three flower species:

[Wild Irises | Discover Valdez](https://images.openai.com/static-rsc-4/ZwGHwRkjgV6HlV1pxsuT6w3uoBXQFalOYJZh5lKzK_Etrq46xGGfkXdU56PxJ2QkWRQXncz9QTqTkqU4h5Fqej_jZYXPzeZRUbcGor_7a9FpqmaECYrtURet4r-R64R7pEql9mKmjHiw3lMghr7-OHcmYenNwRLgYTs2bqbhs2Q?purpose=inline)

Setosa

[File:Iris versicolor 3.jpg - Wikimedia Commons](https://images.openai.com/static-rsc-4/oibbROqpsMz45eA0g5GGBYp6s87MbUuqOErA3K9X8-vxX5j6ELp6_9rRdWILnbbo29Et5RDFvKJYwhYDYgA4Pi5C9kNPU4Tnut73hEwPHgZ-9zRZ1DuE_fuMeHoEPftEkoDvNweD7gL3FOp8evkEi2KxO_sbg7bieANsSrKnMk8?purpose=inline)

Versicolor

[Southern Blue Flag Iris Seeds | Iris Virginica Shrevei Seeds](https://images.openai.com/static-rsc-4/H-6zJM6O3FEoZn_TsN64XCAkcsuX-63QQI1h2TJkfSnsE4lS32llSzb_ENof4HfMapAkwCvLiJW3ZZZ9H8k33qQOZcADLObMduhu28pIRlY7H3XlmKQ8DfM0zsEubZ9-utu0TIDbX6hKJrUTKzwXH8Cc7l51JjSJfQiRVPgAn2A?purpose=inline)

Virginica

Your uploaded `iris.csv` has 150 records and five columns.

| Column       | Meaning                 |
| ------------ | ----------------------- |
| sepal_length | Sepal length            |
| sepal_width  | Sepal width             |
| petal_length | Petal length            |
| petal_width  | Petal width             |
| species      | Flower species (target) |

Our task is to predict the flower species using its four measurements.

## **2. Understand the concepts**

**What is Sequential?**

A model in which neural network layers are arranged one after another.

**What is Dense?**

A fully connected layer. Every neuron connects to all neurons in the previous layer.

**What is classification?**

Predicting which category an input belongs to.

**What is hyperparameter tuning?**

Experimenting with different model settings to find a configuration that performs well.

The assignment specifically asks us to change:

| Hyperparameter | Meaning                                 |
| -------------- | --------------------------------------- |
| Learning rate  | How much weights change during training |
| Architecture   | Number of layers and neurons            |
| Epochs         | Number of complete training cycles      |

## **3. Understand our neural network architecture**

**Input layer**

4 input features

**Hidden layer 1**

16 neurons — ReLU

**Hidden layer 2**

8 neurons — ReLU

**Output layer**

3 neurons — Softmax

Why three output neurons?

Because we have three possible flower species.

## **4. Complete Python code**

Use your uploaded `iris.csv`.

Install TensorFlow if necessary:

```
!pip install tensorflow pandas numpy scikit-learn
```

```
import pandas as pdimport numpy as npfrom sklearn.model_selection import train_test_splitfrom sklearn.preprocessing import StandardScaler, LabelEncoderfrom tensorflow.keras.models import Sequentialfrom tensorflow.keras.layers import Dense, Inputfrom tensorflow.keras.optimizers import Adam# 1. Load datasetdata = pd.read_csv("iris.csv")print(data.head())print(data.shape)# 2. Separate input and outputX = data.drop("species", axis=1)y = data["species"]# 3. Encode target labelsencoder = LabelEncoder()y = encoder.fit_transform(y)# 4. Split datasetX_train, X_test, y_train, y_test = train_test_split(    X, y,    test_size=0.2,    random_state=42,    stratify=y)# 5. Scale input featuresscaler = StandardScaler()
```

## **5. Code explanation**

Let's understand the important statements.

**Step 1 — Read CSV**

```
data = pd.read_csv("iris.csv")
```

Reads the dataset using Pandas.

**Step 2 — Separate features and target**

```
X = data.drop("species", axis=1)y = data["species"]
```

- X = flower measurements.
- y = flower species.

We want the model to learn the relationship between X and y.

**Step 3 — Label encoding**

```
encoder = LabelEncoder()y = encoder.fit_transform(y)
```

Converts text labels into numbers.

For example:

- Setosa → 0
- Versicolor → 1
- Virginica → 2

**Step 4 — Train-test split**

```
train_test_split(X, y, test_size=0.2)
```

Divides the dataset:

- 80% training = 120 records.
- 20% testing = 30 records.

Why?

We train the model on one portion and check its performance on data it hasn't seen.

**Step 5 — Feature scaling**

```
scaler = StandardScaler()
```

Makes numerical features comparable in scale.

**Step 6 — Create model**

```
model = Sequential()
```

Creates the neural network.

```
model.add(Dense(neurons, activation='relu'))
```

Creates fully connected hidden layers.

```
model.add(Dense(3, activation='softmax'))
```

Creates three output neurons.

Softmax converts output scores into probabilities for each species.

**Step 7 — Compile**

```
model.compile(    optimizer=Adam(learning_rate=lr),    loss='sparse_categorical_crossentropy',    metrics=['accuracy'])
```

- Adam: Optimizes model weights.
- Learning rate: Controls update size.
- Loss: Measures prediction error.
- Accuracy: Measures correct predictions.

**Step 8 — Train**

```
model.fit(X_train, y_train, epochs=epochs)
```

The neural network learns from the training data.

**Step 9 — Predict**

```
np.argmax(predictions, axis=1)
```

Returns the class index with the highest probability.

## **6. Hyperparameter tuning**

Our experiments:

| Experiment | Learning rate | Architecture | Epochs |
| ---------- | ------------- | ------------ | ------ |
| 1          | 0.01          | 16, 8        | 50     |
| 2          | 0.001         | 16, 8        | 100    |
| 3          | 0.001         | 32, 16       | 100    |
| 4          | 0.0001        | 32, 16       | 150    |

Observe the accuracy and loss after each experiment.

There is no guaranteed best configuration. Results depend on the data and training process.

## **7. Expected output**

Your output should show:

- First few dataset records.
- Dataset dimensions: `(150, 5)`.
- Different learning rates and architectures.
- Test loss and test accuracy for each experiment.
- Predicted and actual flower species.

## **8. Viva questions**

1. What is Iris dataset? A dataset containing measurements of three flower species.
2. What is Sequential model? A model where layers are arranged sequentially.
3. What is Dense layer? A fully connected neural network layer.
4. What is ReLU? An activation function used in hidden layers.
5. What is Softmax? An activation function that produces class probabilities.
6. What is an epoch? One complete pass through the training dataset.
7. What is learning rate? The size of weight updates during training.
8. Why use StandardScaler? To standardize numerical input features.

# **Practical 5 — F) Diabetes Dataset Classification**

### **Exact question from PDF**

> Design and implement a sequential, dense neural network that acts as a classifier for the diabetes dataset provided to you in class, tune your neural network with different hyperparameter values for learning rate, architecture and epochs.&#x20;
>
> All Pract Assignments ML.pdf

## **1. Concept**

This is similar to the Iris practical.

The difference is that instead of predicting a flower species, we predict whether a person has diabetes.

This is a **Binary Classification** problem.

| Output | Meaning     |
| ------ | ----------- |
| 0      | No diabetes |
| 1      | Diabetes    |

### **What is binary classification?**

Predicting one of two possible categories.

Examples:

- Spam / Not Spam
- Pass / Fail
- Diabetes / No Diabetes

## **2. Dataset**

Your diabetes CSV is not among the uploaded files.

As requested, we'll use generated sample data for this practical. The following code creates 500 synthetic records with eight familiar diabetes-related feature names.

Sample data — not your college dataset

The generated data is only for learning and demonstrating the practical. It is not real patient data and cannot be used for medical conclusions.

## **3. Approach**

Our architecture:

**Input layer**

8 features

**Hidden layer**

32 neurons — ReLU

**Hidden layer**

16 neurons — ReLU

**Output layer**

1 neuron — Sigmoid

## **4. Complete Python code**

```
import numpy as npimport pandas as pdfrom sklearn.datasets import make_classificationfrom sklearn.model_selection import train_test_splitfrom sklearn.preprocessing import StandardScalerfrom tensorflow.keras.models import Sequentialfrom tensorflow.keras.layers import Dense, Inputfrom tensorflow.keras.optimizers import Adam# 1. Generate sample diabetes-style dataX, y = make_classification(    n_samples=500,    n_features=8,    n_informative=5,    n_redundant=1,    n_classes=2,    random_state=42)columns = [    'Pregnancies', 'Glucose', 'BloodPressure',    'SkinThickness', 'Insulin', 'BMI',    'DiabetesPedigreeFunction', 'Age']data = pd.DataFrame(X, columns=columns)data['Outcome'] = yprint(data.head())print(data.shape)# 2. Separate inputs and outputX = data.drop('Outcome', axis=1)
```

## **5. Explanation of code**

This practical uses the same basic structure as Iris, but the dataset and output layer differ.

| Code                             | Purpose                                     |
| -------------------------------- | ------------------------------------------- |
| `make_classification()`          | Generates sample binary classification data |
| `n_samples=500`                  | Generates 500 records                       |
| `n_features=8`                   | Creates eight input features                |
| `X`                              | Input data                                  |
| `y`                              | Diabetes class                              |
| `StandardScaler()`               | Scales input values                         |
| `Dense(1, activation='sigmoid')` | Produces one binary prediction              |
| `binary_crossentropy`            | Loss function for binary classification     |
| `Adam()`                         | Optimizer                                   |

### **Important: Why Sigmoid?**

```
model.add(Dense(1, activation='sigmoid'))
```

Sigmoid produces a probability between 0 and 1.

For example:

- 0.20 → predicted class 0
- 0.85 → predicted class 1

We use 0.5 as the decision threshold:

```
predictions = (probabilities >= 0.5).astype(int)
```

### **Why binary crossentropy?**

Because we have only two output classes: 0 and 1.

## **6. Hyperparameter tuning**

| Experiment | Learning rate | Architecture | Epochs |
| ---------- | ------------- | ------------ | ------ |
| 1          | 0.01          | 16, 8        | 50     |
| 2          | 0.001         | 32, 16       | 100    |
| 3          | 0.0001        | 32, 16       | 150    |

Compare the accuracy and loss.

## **7. Viva questions**

1. What is diabetes classification? Predicting whether a record belongs to the diabetes or non-diabetes class.
2. What is binary classification? Classification into two categories.
3. Why use sigmoid? To generate a probability between 0 and 1.
4. Why binary crossentropy? It measures errors in binary classification.
5. What is an optimizer? An algorithm that updates model weights to reduce loss.
6. What is feature scaling? Bringing features to comparable numerical scales.

# **Practical 6 — G) Heart Disease Classification**

### **Exact question from PDF**

> Design and implement a sequential, dense neural network that acts as a classifier for the heart dataset provided in the shared folder, tune your neural network with different hyperparameter values for learning rate, architecture and epochs.&#x20;
>
> All Pract Assignments ML.pdf

## **1. Concept**

We now predict whether a patient has heart disease using medical attributes.

This is another **Binary Classification** problem after converting the target into two categories.

Your uploaded `heart.csv` contains:

- 303 patient records.
- 13 input features.
- 1 target column: `heartdisease`.

Some important features:

| Feature      | Meaning                |
| ------------ | ---------------------- |
| age          | Patient's age          |
| sex          | Sex coding             |
| cp           | Chest pain type        |
| trestbps     | Resting blood pressure |
| chol         | Cholesterol            |
| thalach      | Maximum heart rate     |
| oldpeak      | ST depression          |
| heartdisease | Target                 |

**Important observation:** Your target column contains values 0, 1, 2, 3 and 4.

For this practical, we'll convert it into:

- 0 → No heart disease
- 1 → Heart disease present (original values 1–4)

This is a binary interpretation of your dataset.

## **2. Approach**

Our steps:

1. Load `heart.csv`.
2. Handle missing values.
3. Separate features and target.
4. Convert target into binary classes.
5. Split into training and testing datasets.
6. Scale features.
7. Create Sequential Dense Neural Network.
8. Tune hyperparameters.
9. Evaluate and predict.

### **Architecture**

**Input layer**

13 features

**Hidden layer 1**

32 neurons — ReLU

**Hidden layer 2**

16 neurons — ReLU

**Output layer**

1 neuron — Sigmoid

## **3. Complete Python code**

Use your uploaded `heart.csv`.

```
import pandas as pdimport numpy as npfrom sklearn.model_selection import train_test_splitfrom sklearn.preprocessing import StandardScalerfrom sklearn.impute import SimpleImputerfrom sklearn.metrics import accuracy_score, confusion_matrixfrom tensorflow.keras.models import Sequentialfrom tensorflow.keras.layers import Dense, Inputfrom tensorflow.keras.optimizers import Adam# 1. Load datasetdata = pd.read_csv("heart.csv")print(data.head())print(data.shape)# 2. Handle missing valuesdata = data.replace("?", np.nan)for col in data.columns:    data[col] = pd.to_numeric(data[col], errors='coerce')# 3. Separate features and targetX = data.drop("heartdisease", axis=1)# Convert target into binary classificationy = (data["heartdisease"] > 0).astype(int)# 4. Split datasetX_train, X_test, y_train, y_test = train_test_split(    X, y,    test_size=0.2,    random_state=42,
```

## **4. Understand the code**

The important new concept is handling missing values.

### **Step 1 — Replace question marks**

```
data = data.replace("?", np.nan)
```

Some entries in your dataset contain `?`.

This represents missing information.

We replace it with NumPy's missing-value representation.

### **Step 2 — Convert target into binary**

```
y = (data["heartdisease"] > 0).astype(int)
```

This converts:

| Original value | New value |
| -------------- | --------- |
| 0              | 0         |
| 1              | 1         |
| 2              | 1         |
| 3              | 1         |
| 4              | 1         |

### **Step 3 — Imputation**

```
imputer = SimpleImputer(strategy='median')
```

Imputation means replacing missing values with suitable values.

Here, we use the median of each feature, calculated from the training data.

### **Step 4 — Feature scaling**

```
scaler = StandardScaler()
```

Standardizes features before neural network training.

### **Step 5 — Output layer**

```
Dense(1, activation='sigmoid')
```

One output neuron because we have two classes.

### **Step 6 — Loss function**

```
loss='binary_crossentropy'
```

Used for binary classification.

### **Step 7 — Confusion matrix**

```
confusion_matrix(y_test, predictions)
```

Shows the number of correct and incorrect predictions for both classes.

## **5. Hyperparameter tuning**

| Experiment | Learning rate | Architecture | Epochs |
| ---------- | ------------- | ------------ | ------ |
| 1          | 0.01          | 16, 8        | 50     |
| 2          | 0.001         | 32, 16       | 100    |
| 3          | 0.0001        | 32, 16       | 150    |

Compare test accuracy and loss.

## **6. Viva questions**

**Q1. What is heart disease classification?**

Predicting whether a patient belongs to the heart disease or no-heart-disease class.

**Q2. What is imputation?**

Replacing missing values with suitable values.

**Q3. Why use median?**

It is less affected by extreme values than the mean.

**Q4. What is a confusion matrix?**

A table that shows the model's correct and incorrect classifications.

**Q5. Why sigmoid?**

It produces a probability between 0 and 1 for binary classification.

**Q6. What is binary crossentropy?**

A loss function used for binary classification.

**Note:** This is an educational exercise, not a clinically validated medical prediction system.

# **Practical 7 — H) NAND/NOR Classifier**

### **Exact question from PDF**

> Design and implement a neural network that acts as a NAND/NOR classifier for binary input, Comment on the inability of this NN to classify the i/p data.&#x20;
>
> All Pract Assignments ML.pdf

## **1. Concept: What are NAND and NOR?**

These are logic gates.

**NAND = NOT AND**

It is the opposite of AND.

**NOR = NOT OR**

It is the opposite of OR.

### **NAND truth table**

| A   | B   | NAND |
| --- | --- | ---- |
| 0   | 0   | 1    |
| 0   | 1   | 1    |
| 1   | 0   | 1    |
| 1   | 1   | 0    |

### **NOR truth table**

| A   | B   | NOR |
| --- | --- | --- |
| 0   | 0   | 1   |
| 0   | 1   | 0   |
| 1   | 0   | 0   |
| 1   | 1   | 0   |

## **2. Understand the question**

We need to design a neural network that implements NAND and NOR logic operations.

The question also asks us to comment on the inability of the network to classify input data.

There is an important theoretical point here:

**A single perceptron can correctly classify NAND and NOR individually.**

They are linearly separable, unlike XOR.

So we will implement both gates and explain this distinction in our practical conclusion.

## **3. Approach**

We'll use the same perceptron formula:

\\[ z=x_1w_1+x_2w_2+b \\]

For NAND:

- Weights = -1, -1
- Bias = 1.5

For NOR:

- Weights = -1, -1
- Bias = 0.5

Activation function:

\\[ f(z)= \begin{cases} 1 & z\geq0\\\ 0 & z<0 \end{cases} \\]

## **4. Complete Python code**

```
import numpy as np# 1. Binary inputsX = np.array([    [0, 0],    [0, 1],    [1, 0],    [1, 1]])# 2. Activation functiondef activation(z):    return 1 if z >= 0 else 0# 3. Function to predict gate outputdef predict_gate(X, weights, bias):    results = []    for inputs in X:        z = np.dot(inputs, weights) + bias        output = activation(z)        results.append(output)    return results# 4. NAND weights and biasnand_weights = np.array([-1, -1])nand_bias = 1.5# 5. NOR weights and biasnor_weights = np.array([-1, -1])
```

## **5. Understand the code**

We already know:

- NumPy stores the input combinations.
- Activation converts weighted sums into binary output.
- `np.dot()` calculates the weighted sum.
- `predict_gate()` calculates outputs for all input combinations.

The new part is that we use different weights and biases for NAND and NOR.

### **NAND calculation**

For input `[1,1]`:

\\[ z=(-1\times1)+(-1\times1)+1.5 \\]

\\[ z=-0.5 \\]

Output = 0.

### **NOR calculation**

For input `[0,1]`:

\\[ z=(0\times-1)+(1\times-1)+0.5 \\]

\\[ z=-0.5 \\]

Output = 0.

## **6. Expected output**

```
A  B  NAND  NOR
0  0   1     1
0  1   1     0
1  0   1     0
1  1   0     0
```

## **7. Important conclusion**

The question asks us to comment on the inability of the network.

However, mathematically, a single-layer perceptron CAN classify NAND and NOR individually.

| Logic gate | Single perceptron |
| ---------- | ----------------- |
| AND        | Can classify      |
| OR         | Can classify      |
| NAND       | Can classify      |
| NOR        | Can classify      |
| XOR        | Cannot classify   |

If the examiner expects a failure observation for NAND/NOR, clarify whether a specific restricted network or combined task is intended. We should not incorrectly claim that NAND and NOR are not linearly separable.

## **8. Viva questions**

**Q1. What is NAND?**

NOT AND. It produces the opposite output of AND.

**Q2. What is NOR?**

NOT OR. It produces the opposite output of OR.

**Q3. Can a single perceptron implement NAND?**

Yes.

**Q4. Can a single perceptron implement NOR?**

Yes.

**Q5. Which logic gate cannot be implemented by a single-layer perceptron?**

XOR.

# **Section I — Final revision**

7 practicals covered

| Practical    | Main concept              | Important function |
| ------------ | ------------------------- | ------------------ |
| A — AND      | Perceptron                | Step activation    |
| B — OR       | Perceptron                | Step activation    |
| D — XOR      | Linear separability, MLP  | `MLPClassifier`    |
| E — Iris     | Multiclass classification | Softmax            |
| F — Diabetes | Binary classification     | Sigmoid            |
| G — Heart    | Binary classification     | Sigmoid            |
| H — NAND/NOR | Logic gates               | Step activation    |

### **Check your understanding**

**Section I mini test**

5 questions

**1. Which logic gate cannot be classified using a single-layer perceptron?**

AND

OR

XOR

NAND

**2. Which activation function is generally used for binary classification output?**

ReLU

Softmax

Sigmoid

Step only

**3. How many output neurons do we use for Iris classification?**

1

2

3

4

**4. What does one epoch mean?**

One prediction

One complete pass through training data

One hidden layer

One neuron

**5. Which function is used to scale features?**

LabelEncoder

StandardScaler

train_test_split

argmax

Check answers

**Next: Section II — Find-S and Candidate Elimination.**

We'll learn the concept of hypothesis, general and specific boundaries, and how Machine Learning learns rules from the EnjoySports dataset. We'll use your uploaded `enjoysport.csv` and `enjoysports.txt` rather than invented data.
