// TA GUIDE: READ XOR -> BUILD NETWORK -> PREDICT -> CHECK GRADIENTS -> TRAIN -> TEST
// This file is the small correctness test for the main Mushroom neural network.
// XOR is useful because a network needs nonlinearity to learn it.
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cmath>
#include <random>
#include <iomanip>
#include <algorithm>
using namespace std;

// STEP 1: Each example has two numerical inputs and one correct 0/1 answer.
struct Example {
    vector<double> features;
    int label;
};

// Small numeric CSV with columns x1,x2,label.
// STEP 2: Read the four XOR examples from CSV (x1, x2, label).
vector<Example> readData(const string& filename) {
    vector<Example> data;
    ifstream file(filename);
    if (!file) {
        cerr << "Could not open " << filename << '\n';
        return data;
    }
    string line;
    getline(file, line); // Header.
    while (getline(file, line)) {
        if (line.empty()) continue;
        stringstream row(line);
        string a, b, y;
        if (!getline(row, a, ',') || !getline(row, b, ',') ||
            !getline(row, y, ',')) continue;
        data.push_back({{stod(a), stod(b)}, stoi(y)});
    }
    return data;
}

// ACTIVATION: Map a weighted sum into (0, 1); enables nonlinear learning.
double sigmoid(double x) {
    if (x >= 0) return 1.0 / (1.0 + exp(-x));
    double e = exp(x);
    return e / (1.0 + e);
}

// STEP 3: Create a 2-input -> 4-hidden -> 1-output network.
// Store input-to-hidden weights, hidden biases, output weights, output bias.
struct NeuralNetwork {
    vector<vector<double>> hiddenWeights;
    vector<double> hiddenBiases;
    vector<double> outputWeights;
    double outputBias;

    // Give each neuron random starting weights; seed 42 makes results repeatable.
    NeuralNetwork(int inputs, int hiddenCount)
        : hiddenWeights(hiddenCount, vector<double>(inputs)),
          hiddenBiases(hiddenCount), outputWeights(hiddenCount) {
        mt19937 rng(42);
        uniform_real_distribution<double> dist(-1.0, 1.0);
        for (int h = 0; h < hiddenCount; h++) {
            for (int j = 0; j < inputs; j++)
                hiddenWeights[h][j] = dist(rng);
            hiddenBiases[h] = dist(rng);
            outputWeights[h] = dist(rng);
        }
        outputBias = dist(rng);
    }

    // STEP 4: FORWARD PROPAGATION = make a prediction, without changing weights.
    // PSEUDOCODE: input -> weighted sums + biases -> hidden sigmoid ->
    // output weighted sum + bias -> sigmoid probability.
    // Forward propagation from input to hidden layer and binary output.
    double forward(const vector<double>& x,
                   vector<double>* hiddenOut = nullptr) const {
        vector<double> hidden(hiddenWeights.size());
        for (int h = 0; h < (int)hidden.size(); h++) {
            double z = hiddenBiases[h];
            for (int j = 0; j < (int)x.size(); j++)
                z += hiddenWeights[h][j] * x[j];
            hidden[h] = sigmoid(z);
        }
        double z = outputBias;
        for (int h = 0; h < (int)hidden.size(); h++)
            z += outputWeights[h] * hidden[h];
        if (hiddenOut) *hiddenOut = hidden;
        return sigmoid(z);
    }

    // STEP 5: TRAIN FOR ONE EPOCH (one full pass through all XOR examples).
    // For each example: predict -> measure loss -> backpropagate ->
    // update weights using gradient descent.
    // Stochastic gradient descent with binary cross-entropy loss.
    // Gradients are computed before any weights are updated.
    double trainEpoch(const vector<Example>& data, double learningRate) {
        double loss = 0.0;
        for (const auto& example : data) {
            vector<double> hidden;
            double prediction = forward(example.features, &hidden);
            double clipped = clamp(prediction, 1e-12, 1.0 - 1e-12);
            loss -= example.label * log(clipped)
                  + (1 - example.label) * log(1.0 - clipped);

            // For sigmoid output + binary cross-entropy: dL/dz = p - y.
            // Sigmoid + binary cross-entropy: output error signal = prediction - label.
            double outputDelta = prediction - example.label;
            // CHAIN RULE: carry the output error backward to hidden neurons.
            // hidden*(1-hidden) is sigmoid's derivative.
            vector<double> hiddenDeltas(hidden.size());
            for (int h = 0; h < (int)hidden.size(); h++) {
                hiddenDeltas[h] = outputDelta * outputWeights[h]
                               * hidden[h] * (1.0 - hidden[h]);
            }

            // GRADIENT DESCENT: weight -= learningRate * gradient.
            // Hidden error signals were computed BEFORE these weight changes.
            for (int h = 0; h < (int)hidden.size(); h++)
                outputWeights[h] -= learningRate * outputDelta * hidden[h];
            outputBias -= learningRate * outputDelta;
            for (int h = 0; h < (int)hidden.size(); h++) {
                for (int j = 0; j < (int)example.features.size(); j++)
                    hiddenWeights[h][j] -= learningRate
                                         * hiddenDeltas[h] * example.features[j];
                hiddenBiases[h] -= learningRate * hiddenDeltas[h];
            }
        }
        return loss / data.size();
    }
};


// Independent validation: compare backpropagation derivatives with finite differences.
// No training updates are performed during this test.
// STEP 6: Compute average binary cross-entropy with weights held fixed.
// Gradient checking repeatedly calls this to see how loss changes.
double averageLoss(const NeuralNetwork& network, const vector<Example>& data) {
    double total = 0.0;
    for (const auto& e : data) {
        double p = clamp(network.forward(e.features), 1e-12, 1.0 - 1e-12);
        total -= e.label * log(p) + (1 - e.label) * log(1.0 - p);
    }
    return total / data.size();
}

// STEP 7: CHECK THAT BACKPROPAGATION MATH IS CORRECT.
// PSEUDOCODE: get analytical gradients with chain rule; for each parameter,
// change it slightly up and down, estimate numerical gradient, compare.
// No training updates here; original parameter value is restored.
bool gradientCheck(NeuralNetwork& network, const vector<Example>& data) {
    const int hiddenCount = (int)network.hiddenWeights.size();
    const int inputCount = (int)network.hiddenWeights[0].size();
    vector<vector<double>> hiddenGrad(hiddenCount, vector<double>(inputCount, 0.0));
    vector<double> hiddenBiasGrad(hiddenCount, 0.0);
    vector<double> outputGrad(hiddenCount, 0.0);
    double outputBiasGrad = 0.0;

    // Analytical gradients averaged over all training examples.
    for (const auto& e : data) {
        vector<double> hidden;
        double p = network.forward(e.features, &hidden);
        double delta = p - e.label;
        outputBiasGrad += delta;
        for (int h = 0; h < hiddenCount; ++h) {
            outputGrad[h] += delta * hidden[h];
            double hd = delta * network.outputWeights[h] *
                        hidden[h] * (1.0 - hidden[h]);
            hiddenBiasGrad[h] += hd;
            for (int j = 0; j < inputCount; ++j)
                hiddenGrad[h][j] += hd * e.features[j];
        }
    }
    double n = (double)data.size();
    const double epsilon = 1e-5;
    double maxError = 0.0;
    int checked = 0;

    // Each parameter is perturbed without changing the others.
    auto compare = [&](double& parameter, double analyticSum) {
        double initial = parameter;
        parameter = initial + epsilon;
        double plusLoss = averageLoss(network, data);
        parameter = initial - epsilon;
        double minusLoss = averageLoss(network, data);
        parameter = initial;
        // Finite-difference estimate: change in loss / change in parameter.
        double numerical = (plusLoss - minusLoss) / (2.0 * epsilon);
        double analytic = analyticSum / n;
        maxError = max(maxError, abs(numerical - analytic));
        ++checked;
    };

    for (int h = 0; h < hiddenCount; ++h) {
        for (int j = 0; j < inputCount; ++j)
            compare(network.hiddenWeights[h][j], hiddenGrad[h][j]);
        compare(network.hiddenBiases[h], hiddenBiasGrad[h]);
        compare(network.outputWeights[h], outputGrad[h]);
    }
    compare(network.outputBias, outputBiasGrad);

    // PASS if the largest gap between the two gradient methods is < 1e-6.
    // XOR network checks 17 total trainable weights/biases.
    cout << "Numerical gradient check: " << checked
         << " parameters | Max absolute error: "
         << scientific << setprecision(6) << maxError << fixed << setprecision(4)
         << " | " << (maxError < 1e-6 ? "PASS" : "FAIL") << '\n';
    return maxError < 1e-6;
}

// STEP 8: DEMO THE WHOLE CHECK
// Read XOR -> show initial predictions -> verify gradients ->
// train for 20,000 epochs -> show predictions and training accuracy.
int main(int argc, char* argv[]) {
    string filename = "data/xor.csv";
    if (argc > 1) filename = argv[1];
    vector<Example> data = readData(filename);
    if (data.empty()) return 1;

    NeuralNetwork network(2, 4);
    cout << fixed << setprecision(4);
    cout << "Examples: " << data.size() << '\n';
    cout << "Network: 2 inputs -> 4 hidden neurons -> 1 output\n";
    cout << "Initial predictions before training:\n";
    for (const auto& e : data)
        cout << e.features[0] << ", " << e.features[1]
             << " | Actual: " << e.label
             << " | Probability: " << network.forward(e.features) << '\n';

    // Verify derivatives BEFORE training; stop if the gradient check fails.
    if (!gradientCheck(network, data)) {
        cerr << "Backpropagation gradient check failed; stopping before training.\n";
        return 2;
    }

    const int epochs = 20000;
    const double learningRate = 0.5;
    cout << "Training with backpropagation: " << epochs
         << " epochs, learning rate " << learningRate << '\n';
    // Repeatedly show all four XOR examples to the model.
    // The loss should drop as training progresses.
    for (int epoch = 1; epoch <= epochs; epoch++) {
        double loss = network.trainEpoch(data, learningRate);
        if (epoch == 1 || epoch % 2000 == 0)
            cout << "Epoch " << epoch
                 << " | Cross-entropy loss: " << loss << '\n';
    }

    // FINAL CHECK: threshold at 0.5 and count predictions that match labels.
    // This is training accuracy on the four XOR examples, not test accuracy.
    int correct = 0;
    cout << "Predictions after training:\n";
    for (const auto& e : data) {
        double probability = network.forward(e.features);
        int predicted = probability >= 0.5 ? 1 : 0;
        correct += predicted == e.label;
        cout << e.features[0] << ", " << e.features[1]
             << " | Actual: " << e.label
             << " | Probability: " << probability
             << " | Predicted: " << predicted << '\n';
    }
    cout << "Training accuracy: "
         << 100.0 * correct / data.size()
         << "% (" << correct << "/" << data.size() << ")\n";
    return 0;
}
