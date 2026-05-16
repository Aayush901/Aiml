import numpy as np

# ---------------------------
# STEP 1: XOR Dataset
# ---------------------------
X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]])

y = np.array([[0],
              [1],
              [1],
              [0]])

# Activation functions
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

# Seed for reproducibility
np.random.seed(1)

# Network architecture
input_neurons = 2
hidden_neurons = 10
output_neurons = 1

# Weights initialization
W1 = np.random.rand(input_neurons, hidden_neurons)
W2 = np.random.rand(hidden_neurons, output_neurons)

learning_rate = 0.1
epochs = 5000

# ---------------------------
# Training Loop
# ---------------------------
for epoch in range(epochs):

    # Forward Propagation
    hidden_input = np.dot(X, W1)
    hidden_output = sigmoid(hidden_input)

    final_input = np.dot(hidden_output, W2)
    final_output = sigmoid(final_input)

    # Error calculation
    error = y - final_output
    loss = np.mean(error**2)

    # Backpropagation
    d_output = error * sigmoid_derivative(final_output)
    d_hidden = np.dot(d_output, W2.T) * sigmoid_derivative(hidden_output)

    # Weight updates
    W2 += np.dot(hidden_output.T, d_output) * learning_rate
    W1 += np.dot(X.T, d_hidden) * learning_rate

    # Print progress
    if epoch % 1000 == 0:
        print("Epoch:", epoch)
        print("Hidden Input:\n", hidden_input)
        print("Hidden Output:\n", hidden_output)
        print("Final Output:\n", final_output)
        print("Error:\n", error)
        print("Loss:", loss)
        print("-" * 50)

# Final result
print("Final Output after Training:")
print(final_output)