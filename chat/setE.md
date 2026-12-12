# **Section V – K-Nearest Neighbors (KNN)**

4 practicals

&#x20;Based on your MLOps/ML practical assignment PDF

This section covers **KNN classification**. First understand the concept, then we’ll solve all four questions in the exact PDF order.&#x20;

All Pract Assignments ML.pdf

## **1. Understand KNN**

**K-Nearest Neighbors (KNN)** is a supervised machine learning algorithm used for classification and regression.

Think of it this way: suppose a new student has studied for 6 hours. We want to predict whether the student will Pass or Fail.

KNN:

1. Calculates the distance between the new student and all existing students.
2. Finds the K closest students.
3. Checks their labels.
4. Assigns the majority label to the new student.

For example, if `k = 3` and the nearest neighbors are:

- Pass
- Pass
- Fail

The prediction is **Pass**, because Pass has the majority.

**Euclidean distance formula:**

\\[ d=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2} \\]

[K-Nearest Neighbors (KNN): A Simple Yet Powerful Machine Learning Algorithm | by Balu Anil Kumar | Feb, 2026 | Medium](https://images.openai.com/static-rsc-4/WBq3W4JX7X-wizdNs6PyfAsmJXhNZWKUZOxGhIQ5khuD7mUVmb8aAYpnhSmQYlkggk5Xt4gfUCPnmEXVbZ-d9DY0ZFg3K8Tb-MoET04AHYpP3F1-3wcENMEiOzu9uBmKWFFw9TdIJin0pGMOFXJ5D-XXboPiyeWIG0rZ2mAoMlw?purpose=inline)

[medium.com](https://medium.com/%40baluanilkumar777/k-nearest-neighbors-knn-a-simple-yet-powerful-machine-learning-algorithm-d5043ca512b6?utm_source=chatgpt.com)

**Important:** KNN is distance-based. If features have different scales, use `StandardScaler` so a feature with larger numerical values does not dominate the distance.

### **Install required libraries**

```
pip install numpy pandas matplotlib scikit-learn
```

## **Practical 1: Predict Sugar of Diabetic Patient using BMI and Age (k = 3)**

**Question:** Predict Sugar of Diabetic Patient given BMI and Age using k-NN, assume k = 3.

### **Concept**

Here:

- Input features: `BMI`, `Age`
- Output/target: `Sugar`
- `k = 3`

The algorithm uses BMI and Age to find the three most similar records and predicts the Sugar class.

The PDF's table contains `O` for some Sugar values. We interpret those as digit `0`.

**One detail missing in the question:** It gives the training dataset but does not specify the new patient's BMI and Age. So, below, I'll use an illustrative patient with BMI = 34 and Age = 45. You can change these values.

### **Complete Python code**

```
import pandas as pdfrom sklearn.neighbors import KNeighborsClassifierfrom sklearn.preprocessing import StandardScalerfrom sklearn.pipeline import make_pipeline# Training dataset from the assignmentdata = {    "BMI": [33.6, 26.6, 23.4, 43.1, 35.3,            35.9, 36.7, 25.7, 23.3, 31],    "Age": [50, 30, 40, 67, 23, 67, 45, 46, 29, 56],    "Sugar": [1, 0, 0, 0, 1, 1, 1, 0, 0, 1]}df = pd.DataFrame(data)X = df[["BMI", "Age"]]y = df["Sugar"]# Scaling + KNN classifiermodel = make_pipeline(    StandardScaler(),    KNeighborsClassifier(n_neighbors=3))model.fit(X, y)# Example new patientnew_patient = pd.DataFrame(    [[34, 45]],    columns=["BMI", "Age"])prediction = model.predict(new_patient)print("Predicted Sugar class:", prediction[0])if prediction[0] == 1:    print("Sugar class: 1")else:    print("Sugar class: 0")
```

### **Understand the code**

| Code               | Purpose                          |
| ------------------ | -------------------------------- |
| `X`                | Stores BMI and Age               |
| `y`                | Stores Sugar output              |
| `StandardScaler()` | Scales BMI and Age               |
| `n_neighbors=3`    | Considers 3 nearest records      |
| `fit()`            | Learns from training data        |
| `predict()`        | Predicts the new patient's class |

**Remember:** `1` and `0` are the labels in this assignment. This is a classroom classification exercise, not a medical diagnosis.

## **Practical 2: Classify Red or Blue using Brightness and Saturation**

**Question:** Given the dataset, design a KNN to assign a class label to Brightness = 20 and Saturation = 35.

### **Concept**

Here:

- Input features: `Brightness`, `Saturation`
- Target: `Class`
- Query point: `(20, 35)`

The PDF does not specify K for this question. We'll assume `k = 3` for this demonstration.

### **Manual calculation**

Distance from query point `(20, 35)`:

\\[ d=\sqrt{(Brightness-20)^2+(Saturation-35)^2} \\]

| Brightness | Saturation | Class | Distance (approx.) |
| ---------- | ---------- | ----- | ------------------ |
| 40         | 20         | Red   | 25.00              |
| 50         | 50         | Blue  | 33.54              |
| 60         | 90         | Blue  | 68.01              |
| 10         | 25         | Red   | 14.14              |
| 70         | 70         | Blue  | 61.03              |
| 60         | 10         | Red   | 47.17              |
| 25         | 80         | Blue  | 45.28              |

The three nearest neighbors are:

1. Red – distance 14.14
2. Red – distance 25.00
3. Blue – distance 33.54

Predicted class: Red

Red gets 2 votes out of 3.

### **Complete Python code**

```
import pandas as pdfrom sklearn.neighbors import KNeighborsClassifier# Dataset from assignmentdata = {    "Brightness": [40, 50, 60, 10, 70, 60, 25],    "Saturation": [20, 50, 90, 25, 70, 10, 80],    "Class": ["Red", "Blue", "Blue", "Red",              "Blue", "Red", "Blue"]}df = pd.DataFrame(data)X = df[["Brightness", "Saturation"]]y = df["Class"]# KNN with k = 3 (assumption)model = KNeighborsClassifier(n_neighbors=3)model.fit(X, y)# New datanew_data = pd.DataFrame(    [[20, 35]],    columns=["Brightness", "Saturation"])prediction = model.predict(new_data)print("Predicted class:", prediction[0])
```

### **Expected output**

```
Predicted class: Red
```

**Why?** KNN selects the three closest data points and uses majority voting.

## **Practical 3: Apply KNN on Iris Dataset**

**Question:** Apply k-NN on the Iris dataset.

### **Concept**

The Iris dataset contains flower measurements. We use these measurements to classify a flower into one of three species:

- Setosa
- Versicolor
- Virginica

Input features:

- Sepal length
- Sepal width
- Petal length
- Petal width

Output: Flower species.

We'll use `load_iris()` from Scikit-learn, split the data into training and testing sets, scale the features, and train KNN with `k = 3`.

### **Complete Python code**

```
from sklearn.datasets import load_irisfrom sklearn.model_selection import train_test_splitfrom sklearn.neighbors import KNeighborsClassifierfrom sklearn.preprocessing import StandardScalerfrom sklearn.pipeline import make_pipelinefrom sklearn.metrics import accuracy_score, confusion_matriximport pandas as pd# Load Iris datasetiris = load_iris()X = iris.datay = iris.target# Split into training and testing dataX_train, X_test, y_train, y_test = train_test_split(    X, y, test_size=0.2, random_state=42)# Create KNN modelmodel = make_pipeline(    StandardScaler(),    KNeighborsClassifier(n_neighbors=3))# Train modelmodel.fit(X_train, y_train)# Predict test datay_pred = model.predict(X_test)# Evaluateprint("Accuracy:", accuracy_score(y_test, y_pred))print("Confusion Matrix:")print(confusion_matrix(y_test, y_pred))# Predict a new flowernew_flower = [[5.1, 3.5, 1.4, 0.2]]prediction = model.predict(new_flower)print("Predicted flower:", iris.target_names[prediction[0]])
```

### **Understand the code**

| Code                      | Purpose                                  |
| ------------------------- | ---------------------------------------- |
| `load_iris()`             | Loads the built-in flower dataset        |
| `train_test_split()`      | Divides data into training and testing   |
| `StandardScaler()`        | Scales the four features                 |
| `KNeighborsClassifier(3)` | Creates KNN with 3 neighbors             |
| `accuracy_score()`        | Calculates prediction accuracy           |
| `target_names`            | Converts numeric output into flower name |

**Expected output:** The program displays accuracy, a confusion matrix, and a predicted flower species. The new flower example should be classified as `setosa`.

## **Practical 4: Classify Students as Pass or Fail**

**Question:** Write a Python program to implement KNN classification to classify students as Pass or Fail based on Study_Hours and Sleep_Hours. Use `StudentResult.csv`. Test using the four given records.

### **Concept**

Here:

- Input features: `Study_Hours`, `Sleep_Hours`
- Target: `Result` (Pass/Fail)
- New test records: four students from the assignment.

KNN finds students with similar study and sleep hours and predicts whether each new student will Pass or Fail.

**Dataset note:** The PDF refers to `StudentResult.csv`, but that CSV isn't available here. The code below includes a clearly labelled sample dataset so you can practise. Replace it with your actual CSV when you have it. This example assumes the target column is named `Result`.

### **Sample CSV format**

Your CSV should have this structure:

| Study_Hours | Sleep_Hours | Result |
| ----------- | ----------- | ------ |
| 2           | 5           | Fail   |
| 3           | 6           | Fail   |
| 5           | 6           | Pass   |
| 6           | 7           | Pass   |
| 8           | 8           | Pass   |
| 4           | 5           | Fail   |
| 7           | 7           | Pass   |

### **Complete Python code**

```
import pandas as pdfrom sklearn.neighbors import KNeighborsClassifierfrom sklearn.preprocessing import StandardScalerfrom sklearn.pipeline import make_pipeline# Load the actual CSV filedf = pd.read_csv("StudentResult.csv")# Input and output columnsX = df[["Study_Hours", "Sleep_Hours"]]y = df["Result"]# Create and train KNN modelmodel = make_pipeline(    StandardScaler(),    KNeighborsClassifier(n_neighbors=3))model.fit(X, y)# Test data given in assignmenttest_data = pd.DataFrame([    [5, 6],    [8, 8],    [2, 5],    [7, 7]], columns=["Study_Hours", "Sleep_Hours"])# Predict resultspredictions = model.predict(test_data)# Display predictionstest_data["Predicted_Result"] = predictionsprint(test_data)
```

### **Expected output format**

Your output will look like this:

```
   Study_Hours  Sleep_Hours  Predicted_Result
0            5            6              Pass
1            8            8              Pass
2            2            5              Fail
3            7            7              Pass
```

_Note: These labels are illustrative, based on the sample data above. Your actual predictions depend on the contents of `StudentResult.csv`._

### **Understand the code**

- `read_csv()` loads the student dataset.
- `X` contains study and sleep hours.
- `y` contains Pass/Fail labels.
- `fit()` trains the KNN model.
- `test_data` contains the four new students from the PDF.
- `predict()` predicts their results.

## **Quick viva preparation**

| Question                              | Answer                                                                          |
| ------------------------------------- | ------------------------------------------------------------------------------- |
| 1. What is KNN?                       | A supervised, distance-based machine learning algorithm.                        |
| 2. What does K stand for?             | Number of nearest neighbors considered.                                         |
| 3. What is Euclidean distance?        | A method to calculate distance between two data points.                         |
| 4. What is majority voting?           | Selecting the class that occurs most among the K neighbors.                     |
| 5. Is KNN supervised or unsupervised? | Supervised.                                                                     |
| 6. Why do we use StandardScaler?      | To bring features to a comparable scale.                                        |
| 7. What happens if K = 1?             | Prediction depends on only the closest neighbor.                                |
| 8. What happens if K is too large?    | The model may consider too many distant points and underfit.                    |
| 9. Can KNN be used for regression?    | Yes, it can predict numerical values too.                                       |
| 10. What is the disadvantage of KNN?  | Prediction can be slow for large datasets because it calculates many distances. |

## **Section V – Quick revision**

| Practical | Dataset                | Algorithm          |
| --------- | ---------------------- | ------------------ |
| 1         | BMI, Age, Sugar        | KNN, k = 3         |
| 2         | Brightness, Saturation | KNN, assumed k = 3 |
| 3         | Iris                   | KNN, k = 3         |
| 4         | StudentResult.csv      | KNN, k = 3         |

**The most important things to remember:**

- `fit()` → Train the model.
- `predict()` → Predict new data.
- `n_neighbors=3` → Use 3 nearest neighbors.
- `StandardScaler()` → Scale features.
- `accuracy_score()` → Evaluate classification accuracy.

## **Progress**

**Machine Learning practicals**

Section V covered

Section I – Neural Networks

Section II – Find-S and Candidate Elimination

Section III – Naive Bayes

Section IV – Random Forest

Section V – KNN

One important thing: before your college practical, replace the sample datasets in Practicals 1 and 4 with the actual files if your teacher has provided them. The sample predictions are for learning the implementation, not official dataset results.

**Next, I can take you through Section VI if it is present in your lab book, using the same question-by-question format.**
