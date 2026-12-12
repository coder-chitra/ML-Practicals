# **SECTION III — NAIVE BAYES CLASSIFICATION**

3 practicals

This section introduces a new Machine Learning algorithm: **Naive Bayes Classifier**.

In Section I, we used Neural Networks. In Section II, we learned rules using training examples.

Now we'll learn how a computer uses probability to predict a category.

We'll follow your PDF's exact sequence:

1. Multinomial Naive Bayes — Text Classification.
2. Naive Bayes Optimal Classifier — Student Performance.
3. Naive Bayes Classifier — Weather Dataset.

All Pract Assignments ML.pdf

## **First understand the concept: What is Naive Bayes?**

Imagine you receive this message:

> "India won the cricket match."

You want to predict whether this sentence belongs to:

- Sports
- Technology
- Politics
- Entertainment

How can a computer decide?

It checks the words:

- India
- won
- cricket
- match

Words such as "cricket" and "match" are commonly associated with Sports.

Naive Bayes uses probability to calculate which category is most likely.

**In simple words: Naive Bayes predicts a class based on the probability of the given input belonging to that class.**

## **1. Bayes' Theorem**

The entire algorithm is based on Bayes' theorem.

\\[ P(A|B)=\frac{P(B|A)\times P(A)}{P(B)} \\]

Let's understand each term.

| Term    | Meaning               |
| ------- | --------------------- |
| P(A)    | Prior probability     |
| P(B\|A) | Likelihood            |
| P(B)    | Evidence              |
| P(A\|B) | Posterior probability |

### **Understand with a simple example**

Suppose:

- 40% of messages are Sports.
- 60% of messages are not Sports.
- 80% of Sports messages contain the word cricket.
- 10% of non-Sports messages contain the word cricket.

What is the probability that a message is Sports if it contains cricket?

\\[ P(Sports|Cricket)= \frac{0.8\times0.4} {0.8\times0.4+0.1\times0.6} \\]

\\[ =\frac{0.32}{0.38} \\]

\\[ =0.8421 \\]

84.21%

So the probability of the message belonging to Sports is approximately 84.21%.

This is how Naive Bayes makes predictions.

## **2. Why is it called Naive Bayes?**

It is called _Naive_ because it assumes that features are conditionally independent given the class.

For example, when classifying a message, it treats the words as independent evidence once the category is known.

This assumption simplifies probability calculations.

## **3. Three important concepts**

**1. Prior Probability**

Probability of a class before seeing the input.

Example: 40% of all messages belong to Sports.

**2. Likelihood**

Probability of seeing a particular feature given a class.

Example: Probability of the word "cricket" occurring in Sports messages.

**3. Posterior Probability**

Probability of a class after observing the input.

Example: Probability that a message belongs to Sports after seeing the word "cricket".

## **4. How Naive Bayes works**

**Input data**

Text / Student details / Weather

**Calculate prior probability**

**Calculate likelihood**

**Calculate posterior probability**

**Choose the class with the highest probability**

# **Practical 1 — Multinomial Naive Bayes Classifier**

### **Exact question from PDF**

> Design and implement a Multinomial Naive Bayes Classifier to classify documents into pre-defined types based on likelihood of a word occurring by using Bayes theorem. The data set `multinomial_naive_bayes_text_dataset for slip.csv` is in the shared folder. The dataset will be of text data categorized into four labels: Technology, Sports, Politics and Entertainment. Each entry contains a short sentence or statement related to a specific topic with the label indicating the category it belongs to.&#x20;
>
> All Pract Assignments ML.pdf

## **1. Concept: What is Multinomial Naive Bayes?**

First, understand the word _Multinomial_.

Multinomial Naive Bayes is a classification algorithm commonly used for text classification.

It predicts a category by considering how frequently words occur in each category.

For example, suppose we have these sentences:

| Sentence                         | Category      |
| -------------------------------- | ------------- |
| Python is a programming language | Technology    |
| India won the cricket match      | Sports        |
| Government passed a new law      | Politics      |
| Actor released a new movie       | Entertainment |

Now suppose we receive:

`The cricket team won the match`

The model identifies words such as:

- cricket
- team
- won
- match

It calculates which category is most likely based on the word frequencies learned during training.

**Multinomial Naive Bayes workflow**

**Text dataset**

Sentences + Categories

**Text preprocessing**

Convert words into numerical features

**Train Naive Bayes**

Learn word frequencies and class probabilities

**Predict category**

Technology / Sports / Politics / Entertainment

## **2. Understand the important concept: Bag of Words**

Computers cannot directly understand sentences like humans.

We convert text into numerical values using a technique called **Bag of Words (BoW)**.

Suppose we have:

- Sentence 1: `I love cricket`
- Sentence 2: `I love football`

Our vocabulary becomes:

`I, love, cricket, football`

The sentences become:

| Sentence        | I   | love | cricket | football |
| --------------- | --- | ---- | ------- | -------- |
| I love cricket  | 1   | 1    | 1       | 0        |
| I love football | 1   | 1    | 0       | 1        |

This is called a document-term matrix.

Each number represents the frequency of a word in that sentence.

In Python, we use `CountVectorizer()` to perform this conversion.

## **3. Understand your actual dataset**

Your uploaded dataset contains:

Actual uploaded dataset

- 100 sentences.
- 2 columns: `Text` and `Label`.
- 4 categories.
- 25 records per category.

| Category      | Records |
| ------------- | ------- |
| Technology    | 25      |
| Sports        | 25      |
| Politics      | 25      |
| Entertainment | 25      |

Our task is to predict the category of a new sentence.

## **4. Approach**

1. Read the CSV using Pandas.
2. Separate text and category.
3. Convert sentences into numerical word counts.
4. Divide data into training and testing sets.
5. Train Multinomial Naive Bayes.
6. Calculate accuracy.
7. Predict the category of new sentences.

## **5. Complete Python code**

Save as `multinomial_nb.py`.

```
print("Dataset shape:", data.shape)# 2. Separate input and outputX = data["Text"]y = data["Label"]# 3. Convert text into numerical featuresvectorizer = CountVectorizer()X = vectorizer.fit_transform(X)# 4. Split datasetX_train, X_test, y_train, y_test = train_test_split(    X, y,    test_size=0.2,    random_state=42,    stratify=y)# 5. Create Naive Bayes modelmodel = MultinomialNB()# 6. Train modelmodel.fit(X_train, y_train)# 7. Predict test datapredictions = model.predict(X_test)# 8. Calculate accuracyaccuracy = accuracy_score(y_test, predictions)print("\nAccuracy:", accuracy * 100, "%")# 9. Classification reportprint("\nClassification Report:")print(classification_report(y_test, predictions))# 10. Predict new sentencesnew_sentences = [    "The cricket team won the tournament",    "Python programming improves software development",    "The government announced new policies",    "The actor released a new movie"]# Convert new text into numerical featuresnew_data = vectorizer.transform(new_sentences)# Predict categoriesresults = model.predict(new_data)print("\nNew Sentence Predictions:")for sentence, result in zip(new_sentences, results):    print(sentence, "->", result)
```

## **6. Explanation of code**

**Step 1 — Load dataset**

```
data = pd.read_csv("multinomial_naive_bayes_text_dataset for slip.csv")
```

Reads the text dataset.

**Step 2 — Separate X and y**

```
X = data["Text"]y = data["Label"]
```

- X = Sentences.
- y = Categories.

**Step 3 — CountVectorizer**

```
vectorizer = CountVectorizer()X = vectorizer.fit_transform(X)
```

This is one of the most important steps.

`CountVectorizer()` converts sentences into numerical word counts.

For example:

```
"I love cricket"
```

Might become:

```
[1, 1, 1, 0, 0]
```

The exact vector depends on the complete vocabulary.

**Step 4 — Train-test split**

```
train_test_split(X, y, test_size=0.2)
```

We divide 100 records into:

- Training: 80 records.
- Testing: 20 records.

`stratify=y` keeps the class distribution balanced across both sets.

**Step 5 — Create model**

```
model = MultinomialNB()
```

Creates the Multinomial Naive Bayes classifier.

**Step 6 — Train model**

```
model.fit(X_train, y_train)
```

The model learns word frequencies and class probabilities.

**Step 7 — Predict**

```
predictions = model.predict(X_test)
```

Predicts the category for unseen sentences.

**Step 8 — Accuracy**

```
accuracy_score(y_test, predictions)
```

Calculates the percentage of correctly classified sentences.

**Step 9 — Classification report**

Displays precision, recall and F1-score for each category.

**Step 10 — New predictions**

```
new_data = vectorizer.transform(new_sentences)
```

Very important:

We use `transform()` here, not `fit_transform()`.

Why?

Because the vocabulary has already been learned from the training dataset. New sentences must use the same vocabulary.

## **7. Understand Laplace Smoothing**

Multinomial Naive Bayes uses a technique called Laplace smoothing.

Why?

Suppose the word `cricket` has never appeared in Technology training sentences.

Without smoothing:

\\[ P(cricket|Technology)=0 \\]

A zero probability could make the entire probability product zero.

To avoid this, we add a small value, usually 1.

\\[ P(word|class)= \frac{WordCount+1} {TotalWords+VocabularySize} \\]

Scikit-learn's `MultinomialNB()` uses Laplace smoothing by default (`alpha=1.0`).

## **8. Expected output**

Your output should show:

- Dataset shape: `(100, 2)`.
- Model accuracy.
- Classification report.
- Four predicted categories for the new sentences.

The four new sentences should generally map to their corresponding categories. Exact accuracy should be taken from your actual execution, not assumed in advance.

## **9. Viva questions**

**Q1. What is Naive Bayes?**

A probabilistic classification algorithm based on Bayes' theorem.

**Q2. What is Multinomial Naive Bayes?**

A Naive Bayes algorithm suitable for discrete frequency features, commonly used for text classification.

**Q3. What is Bag of Words?**

A technique that represents text as numerical word frequencies.

**Q4. What is CountVectorizer?**

A Scikit-learn tool that converts text into word-count vectors.

**Q5. What is Laplace smoothing?**

A technique that prevents zero probabilities by adding a small count.

**Q6. Why use MultinomialNB?**

Because our text data is represented as word counts.

**Q7. What is a vocabulary?**

The collection of unique words identified from the training text.

# **Practical 2 — Naive Bayes Optimal Classifier (Student Performance)**

### **Exact question from PDF**

> Implement the NB optimal classifier. Data set is `naive_bayes_student_performance_dataset.csv` in the shared folder.&#x20;
>
> All Pract Assignments ML.pdf

## **1. Concept: What is an Optimal Bayes Classifier?**

First, understand the word _Optimal_.

An Optimal Bayes Classifier predicts the class that has the highest posterior probability.

In simple words:

**Calculate the probability of every possible class and select the class with the highest probability.**

For example, suppose a student has these details:

- Attendance = 90%
- Study hours = 4 hours
- Previous marks = 80
- Assignment completion = 95%

The classifier calculates:

\\[ P(Pass|StudentDetails) \\]

and

\\[ P(Fail|StudentDetails) \\]

Suppose:

| Class | Posterior probability |
| ----- | --------------------- |
| Pass  | 0.90                  |
| Fail  | 0.10                  |

The optimal prediction is Pass because it has the highest posterior probability.

## **2. Important concept: Gaussian Naive Bayes**

Your student dataset contains numerical values.

For example:

- Attendance percentage: 52.6
- Study hours: 0.8
- Previous marks: 42.4
- Assignment completion: 36.8

These are continuous numerical features.

For this dataset, we'll use **Gaussian Naive Bayes (**`GaussianNB`**)**.

Why Gaussian?

Because GaussianNB assumes that each numerical feature follows a Gaussian (normal) distribution within each class.

[Loi gaussienne : guide complet | DataCamp](https://images.openai.com/static-rsc-4/lNc9Qg1e5SKZ9ouoFPqsK_8y_IGNaF_6sy4QE7slnRkAXA3koofgMBV2I7JcMoR4ZKjWmwMe9Dvo6-9i4iNBsBjMAXKfUuLqk-FsuOhDRSSqRJ8rYGN1Y0Fc38MZwcocoG5dK2mJC70x8bJC0hKTlzg86P3OkCZ-Nm6M1mVLuHk?purpose=inline)

[datacamp.com](https://www.datacamp.com/fr/tutorial/gaussian-distribution?utm_source=chatgpt.com)

It estimates the mean and variance of each feature for each class and uses these to calculate likelihoods.

## **3. Understand your actual dataset**

Actual uploaded dataset

Your `naive_bayes_student_performance_dataset.csv` contains:

- 100 records.
- 5 columns.
- 4 input features.
- 1 target column.

| Feature                          | Meaning               |
| -------------------------------- | --------------------- |
| Attendance_Percentage            | Student attendance    |
| Study_Hours_Per_Day              | Daily study hours     |
| Previous_Exam_Marks              | Previous exam marks   |
| Assignment_Completion_Percentage | Assignment completion |
| Result                           | Pass or Fail          |

Target distribution:

| Result | Records |
| ------ | ------- |
| Pass   | 50      |
| Fail   | 50      |

Our task is to predict whether a student will Pass or Fail.

## **4. Approach**

1. Read the CSV using Pandas.
2. Separate input and target.
3. Split training and testing data.
4. Create Gaussian Naive Bayes.
5. Train the classifier.
6. Calculate accuracy.
7. Calculate posterior probabilities.
8. Predict a new student's result.

## **5. Complete Python code**

Save as `student_nb.py`.

```
    "naive_bayes_student_performance_dataset.csv"print("Shape:", data.shape)# 2. Separate input and outputX = data.drop("Result", axis=1)y = data["Result"]# 3. Split datasetX_train, X_test, y_train, y_test = train_test_split(    X, y,    test_size=0.2,    random_state=42,    stratify=y)# 4. Create Gaussian Naive Bayes modelmodel = GaussianNB()# 5. Train modelmodel.fit(X_train, y_train)# 6. Predict test datapredictions = model.predict(X_test)# 7. Calculate accuracyaccuracy = accuracy_score(y_test, predictions)print("\nAccuracy:", accuracy * 100, "%")# 8. Classification reportprint("\nClassification Report:")print(classification_report(y_test, predictions))# 9. Calculate posterior probabilitiesprobabilities = model.predict_proba(X_test)print("\nFirst 5 Posterior Probabilities:")print(pd.DataFrame(    probabilities[:5],    columns=model.classes_))# 10. Predict a new studentnew_student = pd.DataFrame([{    "Attendance_Percentage": 85,    "Study_Hours_Per_Day": 3,    "Previous_Exam_Marks": 70,    "Assignment_Completion_Percentage": 80}])# 11. Calculate class probabilitiesnew_probabilities = model.predict_proba(new_student)# 12. Predict optimal classprediction = model.predict(new_student)print("\nNew Student Probabilities:")for class_name, probability in zip(    model.classes_, new_probabilities[0]):    print(class_name, ":", probability)print("\nPredicted Result:", prediction[0])
```

## **6. Explanation of code**

**Step 1 — Load dataset**

```
data = pd.read_csv("naive_bayes_student_performance_dataset.csv")
```

Reads the actual student dataset.

**Step 2 — Separate input and output**

```
X = data.drop("Result", axis=1)y = data["Result"]
```

- X = Attendance, study hours, previous marks and assignment completion.
- y = Pass or Fail.

**Step 3 — Split data**

```
train_test_split(X, y, test_size=0.2)
```

Divides 100 records:

- 80 training records.
- 20 testing records.

**Step 4 — Create GaussianNB**

```
model = GaussianNB()
```

Creates the Gaussian Naive Bayes classifier.

It calculates statistical information such as mean and variance for the numerical features within each class.

**Step 5 — Train**

```
model.fit(X_train, y_train)
```

Learns from the training dataset.

**Step 6 — Predict**

```
predictions = model.predict(X_test)
```

Predicts Pass or Fail for the test records.

**Step 7 — Posterior probabilities**

```
probabilities = model.predict_proba(X_test)
```

This is important for understanding optimal classification.

It returns the probability of each possible class.

For example, one prediction might look like:

```
Fail    Pass
0.15    0.85
```

The predicted class is Pass.

**Step 8 — New student prediction**

```
new_student = pd.DataFrame([{    "Attendance_Percentage": 85,    "Study_Hours_Per_Day": 3,    "Previous_Exam_Marks": 70,    "Assignment_Completion_Percentage": 80}])
```

We provide a new student's information.

```
model.predict_proba(new_student)
```

Calculates probabilities for Pass and Fail.

```
model.predict(new_student)
```

Selects the class with the highest posterior probability.

## **7. Understanding the optimal decision**

The mathematical rule is:

\\[ \hat C=\arg\max_C P(C|X) \\]

Here:

- \\(C\\) = Possible class.
- \\(X\\) = Student features.
- \\(\arg\max\\) = Select the class with the highest probability.

For example:

\\[ P(Pass|X)=0.85 \\]

\\[ P(Fail|X)=0.15 \\]

Therefore:

\\[ \boxed{Prediction=Pass} \\]

This is the optimal classification decision under equal misclassification costs.

## **8. Expected output**

Your program should display:

- Dataset shape `(100, 5)`.
- Test accuracy.
- Classification report.
- Posterior probabilities.
- Predicted result for the new student.

The actual accuracy and new-student probabilities must come from running your model.

## **9. Viva questions**

**Q1. What is an Optimal Bayes Classifier?**

A classifier that chooses the class with the highest posterior probability.

**Q2. Which Naive Bayes algorithm are we using?**

Gaussian Naive Bayes.

**Q3. Why GaussianNB?**

Because our input features are continuous numerical values.

**Q4. What is a Gaussian distribution?**

A normal probability distribution represented by a bell-shaped curve.

**Q5. What does&#x20;**`predict_proba()`**&#x20;do?**

Returns the probability of each class.

**Q6. What is&#x20;**`argmax`**?**

It selects the index of the highest probability.

**Q7. Does GaussianNB require feature scaling?**

It generally does not require scaling because it estimates each feature's distribution separately, although preprocessing can still be useful in other models.

# **Practical 3 — Naive Bayes Classifier (Weather Dataset)**

### **Exact question from PDF**

> Implement NB classifier for the ‘Weather.csv’. Read a CSV dataset using Pandas. Encode categorical attributes. Implement a Naive Bayes classifier. Calculate posterior probabilities. Predict the optimal class using maximum posterior probability.&#x20;
>
> All Pract Assignments ML.pdf

## **1. Concept: What are categorical attributes?**

So far:

- Practical 1: Text data.
- Practical 2: Numerical student data.

Now we'll work with categorical data.

Categorical data means values represented by categories instead of continuous numbers.

For example:

| Outlook  | Temperature | Humidity | Wind | Play |
| -------- | ----------- | -------- | ---- | ---- |
| Sunny    | Hot         | High     | Weak | No   |
| Overcast | Hot         | High     | Weak | Yes  |
| Rain     | Mild        | High     | Weak | Yes  |

These are categories, not numerical measurements.

Our objective is to predict whether we should play based on the weather conditions.

## **2. Understand your actual Weather.csv**

Actual uploaded dataset

Your dataset contains:

- 14 records.
- 5 columns.
- 4 input attributes.
- 1 target attribute.

| Attribute   | Possible values       |
| ----------- | --------------------- |
| Outlook     | Sunny, Overcast, Rain |
| Temperature | Hot, Mild, Cool       |
| Humidity    | High, Normal          |
| Wind        | Weak, Strong          |
| Play        | Yes, No               |

Our target is `Play`.

- Yes = Play.
- No = Don't Play.

## **3. Concept: What is Label Encoding?**

Computers need numerical representations for categorical values.

We use Label Encoding to convert categories into numbers.

Example:

| Outlook  | Encoded value |
| -------- | ------------- |
| Sunny    | 2             |
| Overcast | 0             |
| Rain     | 1             |

The actual assigned numbers depend on the encoder.

Similarly, we encode Temperature, Humidity, Wind and Play.

**Important:** These numbers are category identifiers, not rankings. For example, Sunny = 2 doesn't mean Sunny is greater than Rain = 1.

## **4. Approach**

1. Load Weather.csv.
2. Separate input attributes and target.
3. Encode categorical attributes.
4. Create a Naive Bayes classifier.
5. Train the classifier.
6. Calculate posterior probabilities.
7. Select the class with maximum probability.

We'll use `CategoricalNB` because all our input features are categorical.

## **5. Complete Python code**

Save as `weather_nb.py`.

```
# 3. Encode categorical input attributesencoders = {}for col in X.columns:    encoder = LabelEncoder()    X[col] = encoder.fit_transform(X[col])    encoders[col] = encoder# 4. Encode targettarget_encoder = LabelEncoder()y = target_encoder.fit_transform(y)print("\nEncoded Dataset:")print(X.head())# 5. Create Naive Bayes modelmodel = CategoricalNB(alpha=1.0)# 6. Train modelmodel.fit(X, y)# 7. Create new weather conditionnew_weather = pd.DataFrame([{    "Outlook": "Sunny",    "Temperature": "Mild",    "Humidity": "High",    "Wind": "Strong"}])# 8. Encode new input using existing encodersfor col in new_weather.columns:    new_weather[col] = encoders[col].transform(        new_weather[col]    )# 9. Calculate posterior probabilitiesprobabilities = model.predict_proba(new_weather)print("\nPosterior Probabilities:")for class_name, probability in zip(    target_encoder.classes_, probabilities[0]):    print(class_name, ":", probability)# 10. Predict optimal classprediction = model.predict(new_weather)result = target_encoder.inverse_transform(prediction)print("\nPredicted Play Decision:", result[0])# 11. Maximum posterior probabilityprint("Maximum Probability:",      probabilities.max())
```

## **6. Explanation of code**

**Step 1 — Read dataset**

```
data = pd.read_csv("Weather.csv")
```

Loads the weather dataset using Pandas.

**Step 2 — Separate input and target**

```
X = data.drop("Play", axis=1)y = data["Play"]
```

- X = Weather conditions.
- y = Play decision.

**Step 3 — Encode categorical attributes**

```
for col in X.columns:    encoder = LabelEncoder()    X[col] = encoder.fit_transform(X[col])
```

Converts text categories into numbers.

For example:

```
Sunny → 2
Rain → 1
Overcast → 0
```

**Step 4 — Encode target**

```
target_encoder = LabelEncoder()y = target_encoder.fit_transform(y)
```

Converts:

- No → 0
- Yes → 1

**Step 5 — Create classifier**

```
model = CategoricalNB(alpha=1.0)
```

Creates a categorical Naive Bayes classifier.

`alpha=1.0` enables Laplace smoothing.

**Step 6 — Train model**

```
model.fit(X, y)
```

Learns probabilities from the weather dataset.

**Step 7 — New weather data**

```
new_weather = pd.DataFrame([{    "Outlook": "Sunny",    "Temperature": "Mild",    "Humidity": "High",    "Wind": "Strong"}])
```

We want to predict whether we should play under these weather conditions.

**Step 8 — Encode new data**

```
new_weather[col] = encoders[col].transform(    new_weather[col])
```

Uses the same encoders that were fitted on the original dataset.

Why?

Because the model expects numerical inputs in the same encoding scheme.

**Step 9 — Posterior probability**

```
probabilities = model.predict_proba(new_weather)
```

Calculates probabilities for both classes.

**Step 10 — Optimal prediction**

```
prediction = model.predict(new_weather)
```

Selects the class having the maximum posterior probability.

## **7. Understand the mathematical calculation**

Suppose we want to predict:

`Sunny, Mild, High, Strong`

Our two possible classes are:

- Yes
- No

Bayes' theorem:

\\[ P(Play|Weather)= \frac{P(Weather|Play)\times P(Play)} {P(Weather)} \\]

Naive Bayes assumes conditional independence of the weather attributes.

Therefore:

\\[ P(Yes|X)\propto P(Yes)\times P(Sunny|Yes)\times P(Mild|Yes) \\]

\\[ \times P(High|Yes)\times P(Strong|Yes) \\]

Similarly, we calculate the probability for No.

Then compare:

\\[ Prediction=\arg\max(P(Yes|X),P(No|X)) \\]

Whichever probability is greater becomes the predicted result.

## **8. Expected output**

The program displays:

```
Weather Dataset:
...

Encoded Dataset:
...

Posterior Probabilities:
No : [calculated probability]
Yes : [calculated probability]

Predicted Play Decision: [Yes or No]
Maximum Probability: [calculated probability]
```

The exact probabilities are calculated by your program using the uploaded dataset and Laplace smoothing.

## **9. Viva questions**

**Q1. What is categorical data?**

Data represented by categories such as Sunny, Rain, Hot and Cold.

**Q2. What is Label Encoding?**

Converting categorical values into numerical labels.

**Q3. Which Naive Bayes algorithm did we use?**

Categorical Naive Bayes.

**Q4. Why CategoricalNB?**

Because our input features contain discrete categories.

**Q5. What is posterior probability?**

The probability of a class after observing the input features.

**Q6. What is maximum posterior probability?**

Selecting the class with the highest calculated posterior probability.

**Q7. Why use Laplace smoothing?**

To prevent zero probabilities when a category hasn't appeared in a particular class.

# **SECTION III — Final revision**

3 practicals covered

## **Compare all three Naive Bayes practicals**

| Practical              | Dataset             | Algorithm       | Input       |
| ---------------------- | ------------------- | --------------- | ----------- |
| 1. Multinomial NB      | Text classification | `MultinomialNB` | Word counts |
| 2. Student performance | Student dataset     | `GaussianNB`    | Numerical   |
| 3. Weather             | Weather.csv         | `CategoricalNB` | Categorical |

## **Most important differences**

**Multinomial Naive Bayes**

Used for word frequencies and text classification.

```
MultinomialNB()
```

**Gaussian Naive Bayes**

Used for continuous numerical data.

```
GaussianNB()
```

**Categorical Naive Bayes**

Used for categorical input features.

```
CategoricalNB()
```

## **Quick revision — Test your understanding**

**Naive Bayes mini test**

5 questions

**1. Which algorithm is suitable for text classification using word counts?**

GaussianNB

MultinomialNB

CategoricalNB

Correct! MultinomialNB works with discrete word-frequency features.

**2. Which algorithm is suitable for student marks and attendance?**

GaussianNB

CategoricalNB

MultinomialNB

Correct! GaussianNB models continuous numerical features.

**3. Which algorithm is suitable for Sunny, Rain, Hot and Cold?**

MultinomialNB

GaussianNB

CategoricalNB

Correct! CategoricalNB handles discrete categorical attributes.

**4. What does posterior probability represent?**

Probability before input

Probability after observing input

Number of records

Correct! Posterior probability is updated after observing the evidence.

**5. What does argmax select?**

Lowest probability

Highest probability

Average probability

Correct! It selects the class with the highest posterior probability.

# **Score: 5/5**

Retry

## **Section III completion checklist**

**Your progress**

# **0/7**

Understand Bayes' theorem, prior, likelihood and posterior

Practical 1 — Multinomial Naive Bayes

Understand Bag of Words and CountVectorizer

Practical 2 — Gaussian Naive Bayes

Understand optimal classification

Practical 3 — Categorical Naive Bayes

Understand Label Encoding and posterior probabilities

**Next: SECTION IV — RANDOM FOREST (3 practicals).**

We'll learn:

1. Random Forest on MNIST.
2. Random Forest on Mental Health data.
3. Random Forest on Customer Purchase data.

We'll first understand Decision Trees, Ensemble Learning, Bootstrap Sampling and Voting, then implement all three using your uploaded datasets.
