
# AND Gate using a Single Neuron

import numpy as np

# Binary input combinations
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

# Expected AND outputs
y = np.array([0, 0, 0, 1])

# Initialize weights and bias
weights = np.array([1, 1])
bias = -1.5

# Step activation function
def activation(z):
    return 1 if z >= 0 else 0

# Predict output
print("AND Gate Results")
print("A  B  Expected  Predicted")

for inputs, expected in zip(X, y):

    # Weighted sum
    z = np.dot(inputs, weights) + bias

    # Activation
    predicted = activation(z)

    print(inputs[0], inputs[1],
          expected, "       ", predicted)
