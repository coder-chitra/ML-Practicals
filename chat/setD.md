# **SECTION IV — RANDOM FOREST**

3 practicals

This section introduces another important Machine Learning algorithm: **Random Forest**.

In Section I, we learned Neural Networks. In Section II, we learned Concept Learning. In Section III, we learned probability-based classification.

Now we'll learn how multiple Decision Trees work together to make a prediction.

We'll follow your PDF's exact sequence:

1. Random Forest on MNIST data.
2. Random Forest on Mental Health data (`RF_MentalHealthdata.csv`).
3. Random Forest on Customer Purchase data (`CustomerPurchase.csv`).

All Pract Assignments ML.pdf

## **First understand the concept: What is Random Forest?**

Imagine you want to predict whether a student will pass an examination.

You ask five people:

- Person 1: Pass
- Person 2: Pass
- Person 3: Fail
- Person 4: Pass
- Person 5: Fail

The majority says Pass.

So your final decision is Pass.

Random Forest works similarly, except instead of people, it uses multiple Decision Trees.

**Random Forest = Collection of Decision Trees working together to make a prediction.**

[Virtual Labs](https://images.openai.com/static-rsc-4/zthFFok43ssFHhpd5WKwgjVggde6qqViEDIwLqqrCaQfrpkBKO_G4sbXEmtQAyoa57G80Nb3QBT78UmZJ57VbGE-BlJWH_hOm76r3QIlrz4bPoZ7g7bkqOB5GbrZalhBgJKi2UebvitBpf6mYJd_r7t5z2TQ8dmQMoH2L9tlxW0?purpose=inline)

[virtual-labs.github.io](https://virtual-labs.github.io/exp-random-forest-dei/theory.html?utm_source=chatgpt.com)

## **1. First understand Decision Trees**

A Decision Tree is a Machine Learning algorithm that makes decisions using conditions.

For example:

**Study hours greater than 3?**

Yes

**Pass**

No

**Fail**

A Decision Tree makes predictions by following conditions from the root node to a leaf node.

## **2. Why do we need Random Forest?**

A single Decision Tree may overfit the training data.

Overfitting means the model memorizes training data but performs poorly on new data.

Random Forest solves this problem by combining multiple trees.

[Virtual Labs](https://images.openai.com/static-rsc-4/bRXln5BFLTRmvepkhHelUU6o6Hl177w1-l5b0ZZ7pCczWTGfn1RRtM9DKRNRVZ1YpJhEl3aa1CA2t1YYUiwi2Jdm4BqSJuiJdFjlo6HVT9ReDUYQnl2D1q4M5Bb2yjaOJFxSOdiQ_Lvu23YlifDUiHohfoMEKvKCNJbJ0A_t1og?purpose=inline)

[virtual-labs.github.io](https://virtual-labs.github.io/exp-random-forest-dei/theory.html?utm_source=chatgpt.com)

### **How Random Forest works**

**Training dataset**

**Random sampling of data**

Bootstrap sampling

**Tree 1**

**Tree 2**

**Tree 3**

**Voting / Aggregation**

**Final prediction**

### **Three important concepts**

| Concept                  | Meaning                                                       |
| ------------------------ | ------------------------------------------------------------- |
| Bootstrap sampling       | Randomly selecting training records with replacement          |
| Random feature selection | Each tree considers a random subset of features at each split |
| Majority voting          | Class with the most tree votes becomes the final prediction   |

For regression, Random Forest generally averages the predictions instead of using majority voting.

## **3. Important Random Forest terms**

| Term                      | Meaning                                 |
| ------------------------- | --------------------------------------- |
| `n_estimators`            | Number of decision trees                |
| `max_depth`               | Maximum depth of each tree              |
| `random_state`            | Controls reproducibility                |
| `fit()`                   | Trains the model                        |
| `predict()`               | Makes predictions                       |
| `accuracy_score()`        | Calculates classification accuracy      |
| `confusion_matrix()`      | Shows correct and incorrect predictions |
| `classification_report()` | Displays precision, recall and F1-score |

We'll use Scikit-learn's `RandomForestClassifier` in all three practicals.

# **Practical 1 — Random Forest on MNIST Dataset**

### **Exact question from PDF**

> 1. Implement Random Forest algorithm on MNIST data.&#x20;
>
>    All Pract Assignments ML.pdf

## **1. Concept: What is MNIST?**

MNIST stands for Modified National Institute of Standards and Technology database.

It is a dataset containing handwritten digits from 0 to 9.

[Keras - MNIST 손글씨 인식하기 · snowdeer's Code Holic](https://images.openai.com/static-rsc-4/JyoVkhuzGTBkOeze7XPzCbWiVI5KVrN0El3h_fVAcHUY0_rqf8pQOfLUvEEiBsp4MxCQpOdSbdAnpiWk79GMF_qB65RUCa1j8PxG05c56FtuMd4GhIXb_Fuz__B0pgAcbu2dEhwGLobtFjsNDKdseBLaSQ2GK3v2Jz_CseGaj_o?purpose=inline)

[snowdeer.github.io](https://snowdeer.github.io/machine-learning/2018/01/09/recognize-mnist-data/?utm_source=chatgpt.com)

For example, a person writes digit 5.

The computer receives an image and predicts whether it represents:

- 0
- 1
- 2
- 3
- 4
- 5
- 6
- 7
- 8
- 9

This is a **Multiclass Classification** problem.

### **Understand the dataset**

The standard MNIST dataset contains:

| Property        | Value           |
| --------------- | --------------- |
| Total images    | 70,000          |
| Training images | 60,000          |
| Testing images  | 10,000          |
| Image size      | 28 × 28 pixels  |
| Classes         | 10 (digits 0–9) |

Each image contains 784 pixel values because:

\\[ 28\times28=784 \\]

Each pixel represents a numerical brightness value.

## **2. How will Random Forest classify an image?**

Suppose you upload a handwritten digit image.

The process:

1. Read the image.
2. Convert it into numerical pixel values.
3. Pass the 784 features to Random Forest.
4. Each Decision Tree predicts a digit.
5. Trees vote.
6. The majority class becomes the final prediction.

## **3. Approach**

We'll use TensorFlow's built-in MNIST dataset.

To make Random Forest training practical on a normal laptop, we'll use:

- 10,000 training images.
- 2,000 testing images.

This is a subset of the real MNIST dataset, not synthetic data.

## **4. Complete Python code**

Install libraries:

```
!pip install tensorflow scikit-learn matplotlib numpy
```

```
import numpy as npimport matplotlib.pyplot as pltfrom tensorflow.keras.datasets import mnistfrom sklearn.ensemble import RandomForestClassifierfrom sklearn.metrics import (    accuracy_score,    confusion_matrix,    classification_report)# 1. Load MNIST dataset(X_train, y_train), (X_test, y_test) = mnist.load_data()print("Training shape:", X_train.shape)print("Testing shape:", X_test.shape)# 2. Display sample imageplt.imshow(X_train[0], cmap='gray')plt.title("Digit: " + str(y_train[0]))plt.axis('off')plt.show()# 3. Flatten imagesX_train = X_train.reshape(len(X_train), -1)X_test = X_test.reshape(len(X_test), -1)# 4. Use a subset for faster trainingX_train = X_train[:10000]y_train = y_train[:10000]X_test = X_test[:2000]y_test = y_test[:2000]print("Training samples:", len(X_train))print("Testing samples:", len(X_test))# 5. Create Random Forest modelmodel = RandomForestClassifier(    n_estimators=100,    random_state=42,    n_jobs=-1)# 6. Train modelmodel.fit(X_train, y_train)# 7. Predictpredictions = model.predict(X_test)# 8. Calculate accuracyaccuracy = accuracy_score(y_test, predictions)
```

## **5. Explanation of code**

**Step 1 — Load MNIST**

```
(X_train, y_train), (X_test, y_test) = mnist.load_data()
```

Loads handwritten digit images.

- `X_train`: Training images.
- `y_train`: Correct digit labels.
- `X_test`: Testing images.
- `y_test`: Correct testing labels.

**Step 2 — Display image**

```
plt.imshow(X_train[0], cmap='gray')
```

Displays the first handwritten digit.

**Step 3 — Flatten images**

```
X_train = X_train.reshape(len(X_train), -1)
```

This is very important.

Originally, one image has:

```
28 rows × 28 columns
```

Random Forest expects a two-dimensional feature matrix:

```
Number of images × Number of features
```

So we convert:

```
28 × 28 → 784
```

**Step 4 — Use subset**

```
X_train = X_train[:10000]
```

Uses only 10,000 training records to reduce training time.

**Step 5 — Create model**

```
model = RandomForestClassifier(    n_estimators=100,    random_state=42,    n_jobs=-1)
```

- 100 decision trees.
- Reproducible random sampling.
- Uses available CPU cores.

**Step 6 — Train**

```
model.fit(X_train, y_train)
```

The Random Forest learns to recognize digit patterns.

**Step 7 — Predict**

```
predictions = model.predict(X_test)
```

Predicts the digit represented by each test image.

**Step 8 — Accuracy**

```
accuracy_score(y_test, predictions)
```

Calculates the percentage of correctly predicted digits.

**Step 9 — Confusion matrix**

```
confusion_matrix(y_test, predictions)
```

Shows which digits were classified correctly and which were confused.

## **6. Expected output**

```
Training shape: (60000, 28, 28)
Testing shape: (10000, 28, 28)

Training samples: 10000
Testing samples: 2000

Accuracy: [calculated percentage]

Confusion Matrix:
[10 x 10 matrix]

Actual Digit: [digit]
Predicted Digit: [digit]
```

Accuracy depends on the selected subset and execution.

## **7. Viva questions**

1. What is MNIST? A handwritten digit image dataset.
2. How many classes are there? Ten classes (0–9).
3. What is image flattening? Converting a 2D image into a 1D feature vector.
4. Why use Random Forest? To combine multiple decision trees and improve generalization.
5. What is `n_estimators`? Number of trees.
6. What is multiclass classification? Predicting one category from more than two possible classes.

# **Practical 2 — Random Forest on Mental Health Dataset**

### **Exact question from PDF**

> 2. Implement Random Forest algorithm on Mental health data (RF_MentalHealthdata.csv).&#x20;
>
>    All Pract Assignments ML.pdf

## **1. Concept: What is Mental Health Classification?**

In this practical, we use Random Forest to classify mental health-related data.

For example, imagine a dataset containing:

| Work hours | Sleep hours | Stress level | Physical activity | Result |
| ---------- | ----------- | ------------ | ----------------- | ------ |
| 9          | 5           | High         | Low               | High   |
| 6          | 8           | Low          | High              | Low    |
| 8          | 6           | Medium       | Medium            | Medium |
| 10         | 4           | High         | Low               | High   |

The model learns relationships between input features and the target category.

Our objective is to predict the target category using Random Forest.

**Important dataset note:** Your assignment PDF identifies `RF_MentalHealthdata.csv`, but that CSV is not available among the files I can currently inspect. So the following is a sample-data demonstration, not your college dataset. The exact target column and features must be checked against the actual CSV before submitting results.

Sample data for learning

## **2. Approach**

We'll demonstrate a three-class classification problem:

- Low
- Medium
- High

Our sample features:

| Feature              | Meaning             |
| -------------------- | ------------------- |
| Work_Hours           | Daily working hours |
| Sleep_Hours          | Daily sleep hours   |
| Stress_Level         | Stress category     |
| Physical_Activity    | Activity level      |
| Mental_Health_Status | Target              |

We'll use:

1. Pandas to create sample data.
2. Label encoding for categorical inputs.
3. Train-test split.
4. Random Forest training.
5. Prediction and accuracy.

## **3. Complete Python code**

```
})print(data.head())# 2. Separate features and targetX = data.drop('Mental_Health_Status', axis=1)y = data['Mental_Health_Status']# 3. Encode categorical columnsencoders = {}for col in X.columns:    if X[col].dtype == 'object':        encoder = LabelEncoder()        X[col] = encoder.fit_transform(X[col])        encoders[col] = encoder# 4. Split dataX_train, X_test, y_train, y_test = train_test_split(    X, y,    test_size=0.2,    random_state=42,    stratify=y)# 5. Create Random Forestmodel = RandomForestClassifier(    n_estimators=100,    random_state=42)# 6. Trainmodel.fit(X_train, y_train)# 7. Predictpredictions = model.predict(X_test)# 8. Accuracyprint("\nAccuracy:",      accuracy_score(y_test, predictions) * 100, "%")# 9. Confusion matrixprint("\nConfusion Matrix:")print(confusion_matrix(y_test, predictions))# 10. Classification reportprint("\nClassification Report:")print(classification_report(    y_test, predictions,    zero_division=0))# 11. Predict a new recordnew_person = pd.DataFrame([{    'Work_Hours': 9,    'Sleep_Hours': 5,    'Stress_Level': 'High',    'Physical_Activity': 'Low'}])# Apply existing encodersfor col, encoder in encoders.items():    new_person[col] = encoder.transform(new_person[col])prediction = model.predict(new_person)print("\nPredicted Mental Health Status:",      prediction[0])
```

## **4. Explanation of code**

**Step 1 — Create sample data**

```
data = pd.DataFrame({...})
```

Creates a DataFrame containing sample mental health records.

We are using sample data because your actual CSV is unavailable here.

**Step 2 — Separate X and y**

```
X = data.drop('Mental_Health_Status', axis=1)y = data['Mental_Health_Status']
```

- X = Input features.
- y = Target category.

**Step 3 — Label Encoding**

```
encoder = LabelEncoder()X[col] = encoder.fit_transform(X[col])
```

Converts categorical text into numerical labels.

For example:

```
High → 0
Low → 1
Medium → 2
```

The actual mapping is determined by the encoder.

**Step 4 — Train-test split**

```
train_test_split(X, y, test_size=0.2)
```

Divides 20 records into:

- 16 training records.
- 4 testing records.

**Step 5 — Create Random Forest**

```
RandomForestClassifier(    n_estimators=100,    random_state=42)
```

Creates a model containing 100 Decision Trees.

**Step 6 — Train**

```
model.fit(X_train, y_train)
```

Learns patterns from the sample records.

**Step 7 — Predict**

```
predictions = model.predict(X_test)
```

Predicts mental health categories.

**Step 8 — Evaluate**

```
accuracy_score(y_test, predictions)
```

Calculates the percentage of correct predictions.

**Step 9 — New prediction**

We create a new person's record and apply the same encoders before predicting.

Important: Never fit a new encoder on the prediction record. Always reuse the original training encoder.

## **5. Expected output**

```
Accuracy: [calculated percentage]

Confusion Matrix:
[calculated matrix]

Classification Report:
[calculated report]

Predicted Mental Health Status: [class]
```

Because this is a tiny, artificially constructed dataset, the accuracy is only a programming demonstration. It has no medical or research validity.

## **6. Viva questions**

**Q1. What is Random Forest?**

An ensemble learning algorithm that combines multiple Decision Trees.

**Q2. What is mental health classification?**

Classifying records into mental health-related categories based on input features.

**Q3. Why use LabelEncoder?**

To convert categorical text values into numerical labels.

**Q4. What is ensemble learning?**

Combining multiple models to produce a stronger prediction.

**Q5. What is&#x20;**`n_estimators=100`**?**

It means the Random Forest contains 100 trees.

**Q6. What is a multiclass problem?**

A classification problem containing more than two possible categories.

# **Practical 3 — Random Forest on Customer Purchase Dataset**

### **Exact question from PDF**

> 3. Implement Random Forest algorithm on Customer purchase data (CustomerPurchase.csv). Load the CSV dataset using Pandas. Preprocess the categorical attributes. Divide the dataset into training and testing sets. Create a Random Forest Classifier using RandomForestClassifier. Train the model using the training dataset. Predict whether customers in the testing dataset will purchase the product. Calculate and display the accuracy of the classifier. Display the confusion matrix and classification report. Predict the purchase decision for a new customer. Use the following test data.&#x20;
>
>    All Pract Assignments ML.pdf

The PDF also provides five new customer records. We'll use those exact records.

## **1. Concept: What is Customer Purchase Prediction?**

Imagine an online shopping company wants to predict whether a customer will purchase a product.

It has information about customers:

- Age
- Gender
- Annual income
- Spending score
- Membership type

Using previous customer records, the model learns purchasing patterns.

For example:

| Age | Gender | Income | Spending score | Membership | Purchase |
| --- | ------ | ------ | -------------- | ---------- | -------- |
| 25  | Female | 25000  | 85             | Gold       | Yes      |
| 45  | Male   | 65000  | 20             | Basic      | No       |
| 32  | Female | 35000  | 78             | Premium    | Yes      |

The model learns from these records and predicts whether a new customer will purchase.

This is a **Binary Classification** problem.

- Yes = Customer purchases.
- No = Customer doesn't purchase.

## **2. Understand the dataset**

The PDF specifies these five input attributes through its new-customer test data:

| Feature         | Data type                               |
| --------------- | --------------------------------------- |
| Age             | Numerical                               |
| Gender          | Categorical                             |
| Annual_Income   | Numerical                               |
| Spending_Score  | Numerical                               |
| Membership_Type | Categorical                             |
| Purchase        | Target (assumed for our sample dataset) |

Sample training data

Your `CustomerPurchase.csv` is not currently available among the files I can inspect.

So we'll generate sample training data with these columns and a `Purchase` target. The target-generation rule is illustrative, not a claim about your college dataset.

## **3. Concept: What is One-Hot Encoding?**

We have categorical features:

- Gender: Male, Female.
- Membership: Basic, Premium, Gold.

Machine Learning algorithms need numerical representations.

One-Hot Encoding converts categories into separate binary columns.

Example:

| Gender | Female | Male |
| ------ | ------ | ---- |
| Female | 1      | 0    |
| Male   | 0      | 1    |

For membership:

| Membership | Basic | Gold | Premium |
| ---------- | ----- | ---- | ------- |
| Basic      | 1     | 0    | 0       |
| Gold       | 0     | 1    | 0       |
| Premium    | 0     | 0    | 1       |

We'll use `OneHotEncoder()`.

## **4. Approach**

1. Create sample customer data.
2. Load it into Pandas.
3. Separate features and target.
4. Identify numerical and categorical columns.
5. Apply One-Hot Encoding to categorical features.
6. Split training and testing data.
7. Create Random Forest.
8. Train and predict.
9. Calculate accuracy.
10. Display confusion matrix and classification report.
11. Predict the five new customers provided in the PDF.

## **5. Complete Python code**

```
# 8. Train modelmodel.fit(X_train, y_train)# 9. Predict test datapredictions = model.predict(X_test)# 10. Calculate accuracyprint("\nAccuracy:",      accuracy_score(y_test, predictions) * 100, "%")# 11. Confusion matrixprint("\nConfusion Matrix:")print(confusion_matrix(    y_test, predictions,    labels=['No', 'Yes']))# 12. Classification reportprint("\nClassification Report:")print(classification_report(    y_test, predictions,    zero_division=0))# 13. New test data from PDFtest_data = pd.DataFrame([    [26, "Female", 5000, 85, "Basic"],    [38, "Male", 7000, 35, "Premium"],    [32, "Female", 35000, 78, "Gold"],    [48, "Male", 65000, 20, "Premium"],    [23, "Male", 18000, 65, "Basic"]], columns=[    "Age",    "Gender",    "Annual_Income",    "Spending_Score",    "Membership_Type"])# 14. Predict new customersnew_predictions = model.predict(test_data)print("\nNew Customer Predictions:")for i, prediction in enumerate(new_predictions):    print(        "Customer", i + 1,        "->", prediction    )
```

## **6. Explanation of code**

**Step 1 — Generate sample data**

```
np.random.seed(42)
```

Ensures that the random sample data is reproducible.

```
n = 500
```

Creates 500 customer records.

**Step 2 — Generate target**

```
data['Purchase'] = np.where(    score >= 3.0, 'Yes', 'No')
```

Creates sample labels using an illustrative rule.

Remember: this is only a substitute for the missing CSV.

**Step 3 — Separate X and y**

```
X = data.drop('Purchase', axis=1)y = data['Purchase']
```

- X = Customer details.
- y = Purchase decision.

**Step 4 — Identify categorical columns**

```
categorical_cols = [    'Gender', 'Membership_Type']
```

These contain text categories.

```
numerical_cols = [    'Age', 'Annual_Income', 'Spending_Score']
```

These contain numerical values.

**Step 5 — One-Hot Encoding**

```
OneHotEncoder(handle_unknown='ignore')
```

Converts categorical values into numerical columns.

`handle_unknown='ignore'` prevents errors if an unseen category appears in new customer data.

**Step 6 — Pipeline**

```
model = Pipeline([    ('preprocessing', preprocessor),    ('classifier', RandomForestClassifier(...))])
```

This is an important concept.

A Pipeline connects preprocessing and model training.

Whenever we call `fit()` or `predict()`, preprocessing happens automatically.

**Step 7 — Train-test split**

```
train_test_split(    X, y,    test_size=0.2)
```

Our 500 records are divided into:

- 400 training records.
- 100 testing records.

**Step 8 — Train**

```
model.fit(X_train, y_train)
```

The Random Forest learns purchasing patterns.

**Step 9 — Predict**

```
predictions = model.predict(X_test)
```

Predicts whether test customers purchase.

**Step 10 — Accuracy**

```
accuracy_score(y_test, predictions)
```

Calculates the percentage of correct predictions.

**Step 11 — Confusion matrix**

```
confusion_matrix(y_test, predictions)
```

Shows correct and incorrect predictions for Yes and No.

**Step 12 — Classification report**

```
classification_report(y_test, predictions)
```

Displays:

- Precision
- Recall
- F1-score
- Support

**Step 13 — New customers**

We use exactly the five customer records provided in your PDF.

```
new_predictions = model.predict(test_data)
```

Predicts the purchase decision for each new customer.

## **7. Expected output**

```
Accuracy: [calculated percentage]

Confusion Matrix:
[calculated matrix]

Classification Report:
[calculated report]

New Customer Predictions:

Customer 1 -> [Yes/No]
Customer 2 -> [Yes/No]
Customer 3 -> [Yes/No]
Customer 4 -> [Yes/No]
Customer 5 -> [Yes/No]
```

The results are only meaningful as a demonstration of the sample-generated rules. When you obtain `CustomerPurchase.csv`, replace the sample data and use its actual target column.

## **8. Viva questions**

**Q1. What is customer purchase prediction?**

Predicting whether a customer will purchase a product based on customer attributes.

**Q2. What is One-Hot Encoding?**

Converting categorical values into separate binary columns.

**Q3. Why use Random Forest?**

It combines multiple Decision Trees to produce a more robust prediction.

**Q4. What is a Pipeline?**

A way to combine preprocessing and model training into one workflow.

**Q5. What is a confusion matrix?**

A table showing correct and incorrect predictions.

**Q6. What is precision?**

Out of all predicted positive cases, the proportion that was actually positive.

**Q7. What is recall?**

Out of all actual positive cases, the proportion correctly identified.

**Q8. What is F1-score?**

The harmonic mean of precision and recall.

# **SECTION IV — Final Revision**

3 practicals covered

## **Compare all three practicals**

| Practical | Dataset           | Type              | Main task              |
| --------- | ----------------- | ----------------- | ---------------------- |
| 1         | MNIST             | Multiclass        | Digit recognition      |
| 2         | Mental Health     | Multiclass sample | Mental health category |
| 3         | Customer Purchase | Binary            | Purchase prediction    |

## **Most important Random Forest code**

Memorize these statements:

| Code                       | Purpose                          |
| -------------------------- | -------------------------------- |
| `RandomForestClassifier()` | Create model                     |
| `n_estimators=100`         | Use 100 trees                    |
| `model.fit()`              | Train model                      |
| `model.predict()`          | Predict classes                  |
| `accuracy_score()`         | Calculate accuracy               |
| `confusion_matrix()`       | Evaluate predictions             |
| `classification_report()`  | Precision, recall, F1            |
| `OneHotEncoder()`          | Encode categories                |
| `train_test_split()`       | Divide training and testing data |

## **Quick understanding test**

**Random Forest mini test**

5 questions

**1. What does Random Forest combine?**

Neural networks

Multiple Decision Trees

Naive Bayes models

Correct! Random Forest combines multiple Decision Trees.

**2. What is the MNIST image size?**

28 × 28

64 × 64

100 × 100

Correct! MNIST images are 28 by 28 pixels.

**3. What does n_estimators=100 mean?**

100 features

100 datasets

100 Decision Trees

Correct! It creates an ensemble of 100 trees.

**4. Which technique converts Gender and Membership into numerical columns?**

StandardScaler

OneHotEncoder

CountVectorizer

Correct! OneHotEncoder converts categorical features into binary columns.

**5. What is bootstrap sampling?**

Sampling with replacement

Removing all duplicate data

Scaling data

Correct! Bootstrap sampling draws records with replacement.

# **Score: 5/5**

Retry

## **Section IV completion checklist**

**Your progress**

# **0/6**

Understand Decision Trees

Understand Bootstrap Sampling and Voting

Practical 1 — MNIST Random Forest

Practical 2 — Mental Health Random Forest

Practical 3 — Customer Purchase Random Forest

Understand accuracy, confusion matrix and classification report

**One thing before we move on:** If you get the original `RF_MentalHealthdata.csv` and `CustomerPurchase.csv`, upload them. We can replace the sample data with the actual college datasets and preserve the exact feature names and target labels.

Section IV covered

**Next: SECTION V — K-Nearest Neighbors (KNN), 4 practicals.**

We'll start with distance calculation, Euclidean distance, choosing K and majority voting. Then we'll solve all four questions in the exact order given in your PDF.
