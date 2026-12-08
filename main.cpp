#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cmath>
#include <random>
#include <iomanip>
using namespace std;

// One labeled example with two input values.
struct Example {
    vector<double> features;
    int label;
};

// Read a small numeric CSV file: x1,x2,label.
vector<Example> readData(string fileName) {
    vector<Example> data;
    ifstream file(fileName);
    if (!file) {
        cout << "Could not open " << fileName << endl;
        return data;
    }
    string line;
    getline(file, line); // Skip the header.
    while (getline(file, line)) {
        if (line.empty()) continue;
        stringstream row(line);
        string a, b, label;
        if (!getline(row, a, ',') || !getline(row, b, ',') ||
            !getline(row, label, ',')) continue;
        Example example;
        example.features = {stod(a), stod(b)};
        example.label = stoi(label);
        data.push_back(example);
    }
    return data;
}

double sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
}

// One hidden layer. Weights and biases are initialized but not trained yet.
struct NeuralNetwork {
    vector<vector<double>> hiddenWeights;
    vector<double> hiddenBiases;
    vector<double> outputWeights;
    double outputBias;

    NeuralNetwork(int inputCount, int hiddenCount) {
        mt19937 generator(42);
        uniform_real_distribution<double> dist(-0.5, 0.5);
        hiddenWeights.resize(hiddenCount, vector<double>(inputCount));
        hiddenBiases.resize(hiddenCount);
        outputWeights.resize(hiddenCount);
        for (int h = 0; h < hiddenCount; h++) {
            for (int j = 0; j < inputCount; j++)
                hiddenWeights[h][j] = dist(generator);
            hiddenBiases[h] = dist(generator);
            outputWeights[h] = dist(generator);
        }
        outputBias = dist(generator);
    }

    // Forward propagation: inputs -> hidden activations -> probability.
    double forward(vector<double> inputs) {
        vector<double> hidden(hiddenWeights.size());
        for (int h = 0; h < (int)hidden.size(); h++) {
            double sum = hiddenBiases[h];
            for (int j = 0; j < (int)inputs.size(); j++)
                sum += hiddenWeights[h][j] * inputs[j];
            hidden[h] = sigmoid(sum);
        }
        double sum = outputBias;
        for (int h = 0; h < (int)hidden.size(); h++)
            sum += outputWeights[h] * hidden[h];
        return sigmoid(sum);
    }
};

int main(int argc, char* argv[]) {
    string fileName = "data/xor.csv";
    if (argc > 1) fileName = argv[1];
    vector<Example> data = readData(fileName);
    if (data.empty()) return 1;

    NeuralNetwork network(2, 4);
    cout << "Examples: " << data.size() << endl;
    cout << "Network: 2 inputs -> 4 hidden neurons -> 1 output" << endl;
    cout << "Initial predictions before training:" << endl;
    cout << fixed << setprecision(4);
    for (Example example : data) {
        double probability = network.forward(example.features);
        int prediction = probability >= 0.5 ? 1 : 0;
        cout << example.features[0] << ", " << example.features[1]
             << " | Actual: " << example.label
             << " | Probability: " << probability
             << " | Predicted: " << prediction << endl;
    }
    cout << "Training is not implemented yet (next step: backpropagation)." << endl;
    return 0;
}
