# Feedforward Neural Network — Project 3

C++17 implementation of a feedforward neural network with at least one hidden layer, developed for a Machine Learning Algorithms course.

## Step 1: Forward propagation

The first version reads a small XOR classification dataset, creates a **2-input, 4-hidden-neuron, 1-output** neural network with deterministic random weights, and performs forward propagation through sigmoid activations.

**Important:** The network is not trained yet. Initial predictions are for checking data loading and the forward pass, not for measuring classification accuracy. We will add backpropagation next.

### Build and run

From the repository root in Codespaces:

```bash
g++ -std=c++17 -O2 main.cpp -o fnn
./fnn data/xor.csv
```

Expected: 4 examples; network architecture printed; probabilities and class predictions for all four XOR observations.

## Planned work

1. Add binary cross-entropy loss and backpropagation for weight updates.
2. Validate training on XOR and independently check gradients.
3. Convert the UCI Mushroom categorical dataset into numerical inputs.
4. Run fixed train/validation/test splits; compare hidden neurons, learning rates and epochs.
5. Report confusion matrices, accuracy, execution time, and memory and compare to our previous classifiers.
