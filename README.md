# Feedforward Neural Network — Project 3

C++17 feedforward neural network implemented from scratch for the Machine Learning Algorithms course.

## Step 2: XOR validation of forward propagation and backpropagation

The network uses 2 numeric inputs, one hidden layer with 4 sigmoid neurons, and one sigmoid output. It implements binary cross-entropy loss and stochastic gradient descent backpropagation with a fixed weight initialization seed (42).

The initial example is the four-row XOR dataset (`data/xor.csv`). The network trains for 20,000 epochs using learning rate 0.5, then reports probabilities, predictions, and **training accuracy**. These four rows are the training examples, **not a held-out test set**.

### Compile and run in GitHub Codespaces

```bash
git pull origin main
g++ -std=c++17 -O2 main.cpp -o fnn
./fnn data/xor.csv
```

The loss should decrease and the final four XOR predictions should be correct. This is a first behavior check, **not yet an independent numerical gradient check**.

## Next steps

1. Add numerical gradient checking to independently validate backpropagation derivatives.
2. Generalize the network to arbitrary numbers of input features and prepare UCI Mushroom observations using training-only one-hot encoding.
3. Use fixed training/validation/test splits and study hidden layer sizes, learning rates, and epochs.
4. Measure classification accuracy, confusion matrices, elapsed time, and peak memory.
5. Compare the results against Decision Tree Induction, Naive Bayes, KNN, and Logistic Regression.
