# **SECTION II — CONCEPT LEARNING**

2 practicals

This section is different from Section I.

In Section I, we learned how neural networks make predictions.

In Section II, we'll learn how a machine can **learn rules from examples**.

We'll use your actual uploaded `enjoysports.txt` dataset for both practicals.

## **First understand the common concept**

### **What is Concept Learning?**

Concept Learning is a Machine Learning technique in which a computer learns a general rule or concept from training examples.

Imagine you want to teach a computer:

"When should we play outdoor sports?"

You provide examples of weather conditions and whether playing was enjoyable.

The computer studies these examples and tries to discover a rule.

For example:

- Sunny, Warm, Normal humidity → Yes
- Sunny, Warm, High humidity → Yes
- Rainy, Cold, High humidity → No

The computer tries to learn which conditions are important.

### **Understand these four terms**

| Term       | Meaning                       |
| ---------- | ----------------------------- |
| Instance   | One training record           |
| Attribute  | A feature/column              |
| Hypothesis | A possible rule               |
| Target     | The result we want to predict |

### **What is a hypothesis?**

A hypothesis is a rule that describes which input conditions produce a positive result.

We use two special symbols:

# **?**

**Question mark**

Means any value is acceptable (general condition).

Example: `Sky = ?` means any weather condition.

# **Ø**

**Null / most-specific symbol**

Means no value has been accepted yet (initial specific hypothesis).

### **Our actual dataset**

Your uploaded `enjoysports.txt` contains the following four records and seven columns.&#x20;

enjoysports.txt

| Sky   | AirTemp | Humidity | Wind   | Water | Forecast | EnjoySport |
| ----- | ------- | -------- | ------ | ----- | -------- | ---------- |
| Sunny | Warm    | Normal   | Strong | Warm  | Same     | Yes        |
| Sunny | Warm    | High     | Strong | Warm  | Same     | Yes        |
| Rainy | Cold    | High     | Strong | Warm  | Change   | No         |
| Sunny | Warm    | High     | Strong | Cool  | Change   | Yes        |

Our target column is `EnjoySport`.

- Yes = Positive example.
- No = Negative example.

We will learn from these examples using two algorithms.

# **Practical 1 — A) Find-S Algorithm**

## **Exact question from PDF**

> Implement the Find-S algorithm on the data set ‘enjoysports’ provided in the shared folder, to induce hypotheses from training data.&#x20;
>
> All Pract Assignments ML.pdf

## **1. Concept: What is Find-S?**

Find-S is a concept learning algorithm that finds the **most specific hypothesis that is consistent with all positive training examples**.

In simple words:

It starts with a very strict rule and gradually makes it more general whenever it encounters a positive example.

**Find-S working**

1. Start with the most specific hypothesis: `Ø`.
2. Read the first training example.
3. If the example is positive (Yes), update the hypothesis.
4. If an attribute differs, replace that attribute with `?`.
5. If the example is negative (No), ignore it.
6. Continue until all records are processed.

### **2. Understand with an example**

Suppose our first positive example is:

`Sunny, Warm, Normal, Strong, Warm, Same`

Our hypothesis becomes:

`<Sunny, Warm, Normal, Strong, Warm, Same>`

Now consider the second positive example:

`Sunny, Warm, High, Strong, Warm, Same`

Compare the two examples:

| Attribute | Example 1 | Example 2 | Updated hypothesis |
| --------- | --------- | --------- | ------------------ |
| Sky       | Sunny     | Sunny     | Sunny              |
| AirTemp   | Warm      | Warm      | Warm               |
| Humidity  | Normal    | High      | ?                  |
| Wind      | Strong    | Strong    | Strong             |
| Water     | Warm      | Warm      | Warm               |
| Forecast  | Same      | Same      | Same               |

Why did Humidity become `?`?

Because the two positive examples have different humidity values. So the algorithm makes that condition general.

### **3. Complete step-by-step dataset calculation**

Our initial hypothesis:

`<Ø, Ø, Ø, Ø, Ø, Ø>`

**Example 1 — Positive**

`Sunny, Warm, Normal, Strong, Warm, Same`

Updated hypothesis:

`<Sunny, Warm, Normal, Strong, Warm, Same>`

**Example 2 — Positive**

`Sunny, Warm, High, Strong, Warm, Same`

Humidity differs.

Updated hypothesis:

`<Sunny, Warm, ?, Strong, Warm, Same>`

**Example 3 — Negative**

`Rainy, Cold, High, Strong, Warm, Change`

Find-S ignores negative examples.

Hypothesis remains:

`<Sunny, Warm, ?, Strong, Warm, Same>`

**Example 4 — Positive**

`Sunny, Warm, High, Strong, Cool, Change`

Water differs: Warm vs Cool.

Forecast differs: Same vs Change.

Final hypothesis:

Final hypothesis

# **\<Sunny, Warm, ?, Strong, ?, ?>**

**Meaning:**

- Sky must be Sunny.
- Air temperature must be Warm.
- Humidity can be anything.
- Wind must be Strong.
- Water can be anything.
- Forecast can be anything.

## **4. Approach**

We'll use:

- Pandas to read the CSV.
- A list to store the hypothesis.
- A loop to process each record.
- Conditions to update only positive examples.

## **5. Complete Python code**

Save as `find_s.py`.

```
import pandas as pd# Step 1: Load datasetdata = pd.read_csv("enjoysports.txt")# Step 2: Separate attributes and targetX = data.iloc[:, :-1].valuesy = data.iloc[:, -1].values# Step 3: Initialize hypothesishypothesis = ["Ø"] * len(X[0])print("Initial Hypothesis:", hypothesis)# Step 4: Find-S algorithmfor i, example in enumerate(X):    # Process only positive examples    if y[i] == "Yes":        for j in range(len(hypothesis)):            if hypothesis[j] == "Ø":                hypothesis[j] = example[j]            elif hypothesis[j] != example[j]:                hypothesis[j] = "?"        print("After example", i + 1, ":", hypothesis)# Step 5: Display final hypothesisprint("\nFinal Hypothesis:")print(hypothesis)
```

## **6. Explanation of code**

**Step 1 — Load dataset**

```
data = pd.read_csv("enjoysports.txt")
```

Reads the dataset.

Even though the extension is `.txt`, its contents are comma-separated, so Pandas can read it like a CSV.

**Step 2 — Separate X and y**

```
X = data.iloc[:, :-1].valuesy = data.iloc[:, -1].values
```

- X contains six input attributes.
- y contains the target `EnjoySport`.

**Step 3 — Initialize hypothesis**

```
hypothesis = ["Ø"] * len(X[0])
```

Creates six empty conditions.

Output:

```
['Ø', 'Ø', 'Ø', 'Ø', 'Ø', 'Ø']
```

Why six?

Because our dataset has six input attributes.

**Step 4 — Process examples**

```
for i, example in enumerate(X):
```

Processes each training example one by one.

**Step 5 — Check positive examples**

```
if y[i] == "Yes":
```

Find-S learns only from positive examples.

Negative examples are ignored.

**Step 6 — Generalize hypothesis**

```
if hypothesis[j] == "Ø":    hypothesis[j] = example[j]
```

If the condition is empty, accept the example's value.

```
elif hypothesis[j] != example[j]:    hypothesis[j] = "?"
```

If the value differs from the existing condition, generalize it using `?`.

## **7. Expected output**

```
Initial Hypothesis: ['Ø', 'Ø', 'Ø', 'Ø', 'Ø', 'Ø']

After example 1:
['Sunny', 'Warm', 'Normal', 'Strong', 'Warm', 'Same']

After example 2:
['Sunny', 'Warm', '?', 'Strong', 'Warm', 'Same']

After example 4:
['Sunny', 'Warm', '?', 'Strong', '?', '?']

Final Hypothesis:
['Sunny', 'Warm', '?', 'Strong', '?', '?']
```

## **8. Limitations of Find-S**

1. It considers only positive examples.
2. It ignores negative examples.
3. It produces only one hypothesis.
4. It cannot tell whether other consistent hypotheses exist.

That's why we have another algorithm: Candidate Elimination.

## **9. Viva questions**

**Q1. What is Find-S?**

An algorithm that finds the most specific hypothesis consistent with positive training examples.

**Q2. Why is it called Find-S?**

Because it searches for the most Specific hypothesis.

**Q3. Does Find-S consider negative examples?**

No, it ignores them.

**Q4. What does&#x20;**`?`**&#x20;represent?**

Any possible value is acceptable.

**Q5. What does&#x20;**`Ø`**&#x20;represent?**

The initial most-specific condition, before any positive example has been processed.

**Q6. What is the final hypothesis in our dataset?**

`<Sunny, Warm, ?, Strong, ?, ?>`

# **Practical 2 — B) Candidate Elimination Algorithm**

## **Exact question from PDF**

> Implement the Candidate Elimination (aka List-Then-Eliminate) algorithm on the ‘enjoy sports.txt’ data set provided in the shared folder, list of all possible hypotheses and eliminating the ones that do not fit the training examples.&#x20;
>
> All Pract Assignments ML.pdf

## **1. Concept: What is Candidate Elimination?**

In Practical 1, we learned Find-S.

Find-S only considers positive examples (Yes).

But what if we also want to learn from negative examples (No)?

That's where Candidate Elimination comes in.

**Candidate Elimination considers BOTH positive and negative examples.**

It maintains two boundaries:

- S = Most Specific boundary.
- G = Most General boundary.

**Understanding S and G**

# **S — Specific boundary**

Contains the most specific hypotheses that fit the training data.

# **G — General boundary**

Contains the most general hypotheses that fit the training data.

All valid hypotheses lie between S and G.

### **2. Difference between Find-S and Candidate Elimination**

| Find-S                    | Candidate Elimination                          |
| ------------------------- | ---------------------------------------------- |
| Uses positive examples    | Uses positive and negative examples            |
| Maintains one hypothesis  | Maintains S and G boundaries                   |
| Ignores negative examples | Uses negative examples to eliminate hypotheses |
| Simpler                   | More comprehensive                             |

## **3. Understand the algorithm visually**

**Candidate Elimination workflow**

**Initialize S and G**

S = Most specific, G = Most general

**Read a training example**

**Positive (Yes)**

- Generalize S.
- Remove G hypotheses that don't cover the example.

**Negative (No)**

- Specialize G.
- Remove S hypotheses that cover the negative example.

**Repeat for all examples**

**Final S and G boundaries**

## **4. Understand the approach using our dataset**

We'll use the same six attributes:

`Sky, AirTemp, Humidity, Wind, Water, Forecast`

The training data:

| No. | Sky   | AirTemp | Humidity | Wind   | Water | Forecast | Output |
| --- | ----- | ------- | -------- | ------ | ----- | -------- | ------ |
| 1   | Sunny | Warm    | Normal   | Strong | Warm  | Same     | Yes    |
| 2   | Sunny | Warm    | High     | Strong | Warm  | Same     | Yes    |
| 3   | Rainy | Cold    | High     | Strong | Warm  | Change   | No     |
| 4   | Sunny | Warm    | High     | Strong | Cool  | Change   | Yes    |

### **Step 1 — Initialize**

S starts with the most specific hypothesis.

\\[ S=\langle Ø,Ø,Ø,Ø,Ø,Ø\rangle \\]

G starts with the most general hypothesis.

\\[ G=\\{\langle ?,?,?,?,?,?\rangle\\} \\]

### **Step 2 — First example (Positive)**

Input:

`Sunny, Warm, Normal, Strong, Warm, Same`

S becomes:

`<Sunny, Warm, Normal, Strong, Warm, Same>`

G becomes the maximally general hypotheses consistent with this positive example:

```
<Sunny, ?, ?, ?, ?, ?>
<?, Warm, ?, ?, ?, ?>
<?, ?, Normal, ?, ?, ?>
<?, ?, ?, Strong, ?, ?>
<?, ?, ?, ?, Warm, ?>
<?, ?, ?, ?, ?, Same>
```

Why six hypotheses?

Because each of the six attributes can independently be restricted to the first example's value while all other attributes remain general.

### **Step 3 — Second example (Positive)**

Input:

`Sunny, Warm, High, Strong, Warm, Same`

Humidity changes from Normal to High.

Therefore:

\\[ S=\langle Sunny,Warm,?,Strong,Warm,Same\rangle \\]

G removes the hypothesis that requires `Humidity = Normal`.

### **Step 4 — Third example (Negative)**

Input:

`Rainy, Cold, High, Strong, Warm, Change`

Output = No.

This example must NOT be covered by our remaining hypotheses.

For example:

- `<Sunny, ?, ?, ?, ?, ?>` already rejects it because Sky is Rainy.
- `<?, Warm, ?, ?, ?, ?>` already rejects it because AirTemp is Cold.
- `<?, ?, ?, ?, ?, Same>` already rejects it because Forecast is Change.

Other hypotheses that cover the negative example are specialized and redundant, so they are removed when a more general valid hypothesis already covers the same region.

S remains unchanged because it does not cover this negative example.

### **Step 5 — Fourth example (Positive)**

Input:

`Sunny, Warm, High, Strong, Cool, Change`

S generalizes Water and Forecast.

Final S:

`<Sunny, Warm, ?, Strong, ?, ?>`

The G boundary removes the hypothesis requiring Forecast = Same because the new positive example has Forecast = Change.

Final G:

```
<Sunny, ?, ?, ?, ?, ?>
<?, Warm, ?, ?, ?, ?>
```

## **5. Complete Python code — Candidate Elimination**

We'll implement the List-Then-Eliminate approach.

The idea is:

1. Generate every possible hypothesis.
2. Check each hypothesis against all training examples.
3. Eliminate hypotheses that disagree with even one example.
4. Find the most specific and most general remaining hypotheses.

For this dataset, we'll use only the attribute values actually present in the uploaded file, plus `?` for a general condition.

There are 486 possible hypotheses in this finite hypothesis space.

```
        for j in range(len(h))    )# Step 6: Eliminate inconsistent hypothesesversion_space = []for h in all_hypotheses:    consistent = True    for example, target in zip(X, y):        prediction = covers(h, example)        if (target == "Yes" and not prediction) or \           (target == "No" and prediction):            consistent = False            break    if consistent:        version_space.append(h)# Step 7: Define generality comparisondef more_general(h1, h2):    return all(        a == "?" or a == b        for a, b in zip(h1, h2)    )# Step 8: Find specific boundary SS = [    h for h in version_space    if not any(        h != other and more_general(h, other)        for other in version_space    )]# Step 9: Find general boundary GG = [    h for h in version_space    if not any(        h != other and more_general(other, h)        for other in version_space    )]# Step 10: Display all consistent hypothesesprint("\nConsistent hypotheses:")for h in version_space:    print(h)# Step 11: Display final boundariesprint("\nSpecific Boundary S:")for h in S:    print(h)print("\nGeneral Boundary G:")for h in G:    print(h)print("\nTotal consistent hypotheses:",      len(version_space))
```

## **6. Understand the code**

Let's understand the new parts.

**Step 1 — Generate possible hypotheses**

```
choices = [    values + ["?"] for values in domains]
```

Suppose Sky has these values:

```
Sunny, Rainy
```

Its possible hypothesis choices are:

```
Sunny, Rainy, ?
```

The same is done for every attribute.

```
all_hypotheses = list(product(*choices))
```

`product()` generates all combinations.

For six attributes, this creates 486 possible hypotheses.

**Step 2 — Check whether a hypothesis matches an example**

```
def covers(h, example):
```

This function checks whether a hypothesis accepts a particular example.

For example:

Hypothesis:

`<Sunny, Warm, ?, ?, ?, ?>`

Example:

`Sunny, Warm, High, Strong, Cool, Change`

Returns `True`.

But if the example is:

`Rainy, Warm, High, Strong, Cool, Change`

Returns `False`.

**Step 3 — Eliminate inconsistent hypotheses**

```
if (target == "Yes" and not prediction) or \   (target == "No" and prediction):
```

Two situations are invalid:

- A hypothesis rejects a positive example.
- A hypothesis accepts a negative example.

Such hypotheses are eliminated.

**Step 4 — Find S**

```
S = [    h for h in version_space    if not any(        h != other and more_general(h, other)        for other in version_space    )]
```

Finds hypotheses that have no strictly more-specific consistent hypothesis.

These are the most specific boundary hypotheses.

**Step 5 — Find G**

```
G = [    h for h in version_space    if not any(        h != other and more_general(other, h)        for other in version_space    )]
```

Finds hypotheses that have no strictly more-general consistent hypothesis.

These are the most general boundary hypotheses.

## **7. Expected final output**

The exact number of consistent hypotheses is calculated by the program. The important boundary results should be:

Specific boundary S

`('Sunny', 'Warm', '?', 'Strong', '?', '?')`

General boundary G

`('Sunny', '?', '?', '?', '?', '?')`

`('?', 'Warm', '?', '?', '?', '?')`

**Interpretation:**

The most specific valid rule requires Sunny weather, Warm temperature and Strong wind.

The most general valid rules are:

- Sky must be Sunny, regardless of the other attributes.
- OR AirTemp must be Warm, regardless of the other attributes.

Both rules are consistent with the four training examples.

## **8. Viva questions**

**Q1. What is Candidate Elimination?**

An algorithm that finds all hypotheses consistent with training data by eliminating inconsistent hypotheses.

**Q2. What is the S boundary?**

The set of maximally specific consistent hypotheses.

**Q3. What is the G boundary?**

The set of maximally general consistent hypotheses.

**Q4. What is List-Then-Eliminate?**

A method that generates all possible hypotheses and removes those that do not fit the training examples.

**Q5. Does Candidate Elimination use negative examples?**

Yes. It uses both positive and negative examples.

**Q6. What is a version space?**

The collection of all hypotheses that correctly classify every training example.

**Q7. What happens when a positive example is received?**

The S boundary is generalized and inconsistent G hypotheses are eliminated.

**Q8. What happens when a negative example is received?**

The G boundary is specialized and inconsistent S hypotheses are eliminated.

# **Section II — Quick comparison and revision**

| Point             | Find-S                        | Candidate Elimination          |
| ----------------- | ----------------------------- | ------------------------------ |
| Main objective    | Find most specific hypothesis | Find all consistent hypotheses |
| Positive examples | Yes                           | Yes                            |
| Negative examples | Ignored                       | Considered                     |
| S boundary        | Not maintained separately     | Maintained                     |
| G boundary        | Not maintained                | Maintained                     |
| Version space     | Not calculated                | Calculated                     |

## **Important concepts to remember**

**Find-S**

Starts with `Ø`, generalizes using positive examples and produces one final hypothesis.

**Candidate Elimination**

Generates hypotheses, eliminates inconsistent ones and maintains S and G boundaries.

**Version Space**

All hypotheses that correctly classify the given training examples.

## **Section II completion checklist**

**Your progress**

# **0/6**

Understand Concept Learning and hypotheses

Practical A — Find-S code executed

Understand positive and negative examples

Practical B — Candidate Elimination code executed

Understand S and G boundaries

Understand Version Space

**Practical tip:** Run both programs using `enjoysports.txt`. Compare the final Find-S hypothesis with the Candidate Elimination S boundary. They should match for this dataset.

Section II covered

**Next: Section III — Naive Bayes (3 practicals).**

We'll start from Bayes' theorem, understand prior probability, likelihood and posterior probability, and then implement Multinomial Naive Bayes using your uploaded text dataset.
