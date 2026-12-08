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

struct Example {
    vector<double> features;
    int label;
};

// Small numeric CSV with columns x1,x2,label.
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

double sigmoid(double x) {
    if (x >= 0) return 1.0 / (1.0 + exp(-x));
    double e = exp(x);
    return e / (1.0 + e);
}

struct NeuralNetwork {
    vector<vector<double>> hiddenWeights;
    vector<double> hiddenBiases;
    vector<double> outputWeights;
    double outputBias;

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
            double outputDelta = prediction - example.label;
            vector<double> hiddenDeltas(hidden.size());
            for (int h = 0; h < (int)hidden.size(); h++) {
                hiddenDeltas[h] = outputDelta * outputWeights[h]
                               * hidden[h] * (1.0 - hidden[h]);
            }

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

    const int epochs = 20000;
    const double learningRate = 0.5;
    cout << "Training with backpropagation: " << epochs
         << " epochs, learning rate " << learningRate << '\n';
    for (int epoch = 1; epoch <= epochs; epoch++) {
        double loss = network.trainEpoch(data, learningRate);
        if (epoch == 1 || epoch % 2000 == 0)
            cout << "Epoch " << epoch
                 << " | Cross-entropy loss: " << loss << '\n';
    }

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
