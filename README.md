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


## Step 6: Automated validation parameter experiments

The original Decision Tree Project 2 stratified 75/25 split (seed 42)
is retained for comparability. To avoid choosing parameters using the test
set, the FNN now defaults to `validate` mode, which holds out an additional
class-stratified 20% of the development partition for validation.

The one-hot encoder is fitted **only** on the fitting/training portion.
The 2,031-example original test partition is not used during sweeps.

Compile and start the validation sweep from Codespaces:

```bash
git pull origin main
g++ -std=c++17 -O2 mushroom_fnn.cpp -o mushroom_fnn
python3 scripts/run_experiments.py
```

The sweep tests 4, 8, 16 and 32 hidden neurons; learning rates 0.001,
0.01, 0.05 and 0.1; and 10, 25, 50 and 100 epochs, with five initialization
seeds each (60 total runs). Each run records accuracy, validation loss,
training time, whole-process elapsed time, and peak resident memory in KB.

Outputs:

- `results/fnn_parameter_runs.csv` — all individual measurements
- `results/fnn_parameter_summary.csv` — means and accuracy standard deviations

After selecting a configuration from validation results, run **one final test**
using `./mushroom_fnn data/mushroom.csv HIDDEN EPOCHS LR test 42`.
This refits on the full 6,093 development examples and evaluates once on
the original 2,031 held-out test observations.

Note: exploratory experiments before this stage already inspected test accuracy
for 4 and 16 hidden units; disclose this in the report rather than claiming
the test partition was never inspected.
