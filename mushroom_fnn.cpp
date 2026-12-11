// TA WALKTHROUGH: READ -> SPLIT -> ENCODE -> BUILD -> PREDICT -> LEARN -> TEST
// This file implements the full Mushroom classifier in C++ from scratch.
// Key functions to explain: Encoder, FNN constructor, predict(), update(), loss().
// Large-scale UCI Mushroom FNN benchmark (C++17, from scratch).
// Compile: g++ -std=c++17 -O2 mushroom_fnn.cpp -o mushroom_fnn
// Run: ./mushroom_fnn data/mushroom.csv 16 50 0.05
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <chrono>
using namespace std;

// STEP 1: DATA REPRESENTATION
// Row = raw categorical data; Sample = numerical inputs for the neural network.
struct Row {
    vector<string> fields;
    string label;
};
struct Sample {
    vector<double> features;
    int label; // e = 0, p = 1
};
// ACTIVATION: sigmoid turns any weighted sum into a number between 0 and 1.
// Hidden layer: introduces nonlinearity. Output layer: poisonous probability.
double sigmoid(double z) {
    if (z >= 0) return 1.0 / (1.0 + exp(-z));
    double e = exp(z);
    return e / (1.0 + e);
}
// STEP 2: READ THE CSV
// PSEUDOCODE: open file -> skip header -> read 22 attributes + class label.
// The class must be 'e' (edible) or 'p' (poisonous).
vector<Row> load(const string& filename) {
    ifstream file(filename);
    if (!file) throw runtime_error("Cannot open " + filename);
    string line;
    getline(file, line);
    vector<Row> rows;
    while (getline(file, line)) {
        if (line.empty()) continue;
        stringstream s(line);
        vector<string> fields;
        string cell;
        while (getline(s, cell, ',')) {
            // csv.writer may produce CRLF line endings; strip trailing CR
            // and other surrounding whitespace from every field.
            const string whitespace = " \t\r\n";
            size_t start = cell.find_first_not_of(whitespace);
            if (start == string::npos) cell.clear();
            else cell = cell.substr(start, cell.find_last_not_of(whitespace) - start + 1);
            fields.push_back(cell);
        }
        if (fields.size() != 23)
            throw runtime_error("Expected 23 fields per row, found " + to_string(fields.size()));
        string label = fields.back();
        fields.pop_back();
        if (label != "e" && label != "p")
            throw runtime_error("Invalid label: [" + label + "]");
        rows.push_back({fields, label});
    }
    return rows;
}
// Identical class ordering, PRNG seed, and shuffle procedure to Project 2.
// STEP 3: FIRST SPLIT
// PSEUDOCODE: group by class -> shuffle with seed 42 -> 75% development,
// 25% test; keep the edible/poisonous class proportions similar.
void project2Split(const vector<Row>& rows, vector<Row>& train, vector<Row>& test) {
    map<string, vector<Row>> groups;
    for (const auto& row : rows) groups[row.label].push_back(row);
    mt19937 rng(42);
    for (const auto& group : groups) {
        vector<Row> entries = group.second;
        shuffle(entries.begin(), entries.end(), rng);
        int n = (int)entries.size();
        int testCount = (int)(n * 0.25 + 0.5);
        if (n >= 2 && testCount < 1) testCount = 1;
        if (testCount >= n) testCount = n - 1;
        for (int i = 0; i < n; ++i)
            (i < testCount ? test : train).push_back(entries[i]);
    }
}
// A deterministic, class-stratified validation subset of the Project 2
// training partition. The original test partition is not touched.
// STEP 4: VALIDATION SPLIT (only during parameter tuning)
// PSEUDOCODE: from development data, reserve 20% for validation;
// train on the other 80%. Do not use the test set to tune settings.
void validationSplit(const vector<Row>& rows, vector<Row>& fit, vector<Row>& validation) {
    map<string, vector<Row>> groups;
    for (const auto& row : rows) groups[row.label].push_back(row);
    mt19937 rng(2026);
    for (const auto& group : groups) {
        vector<Row> entries = group.second;
        shuffle(entries.begin(), entries.end(), rng);
        int n = (int)entries.size();
        int valCount = (int)(n * 0.20 + 0.5);
        for (int i = 0; i < n; ++i)
            (i < valCount ? validation : fit).push_back(entries[i]);
    }
}
// STEP 5: ONE-HOT ENCODING
// PSEUDOCODE: learn category positions from TRAINING data only;
// convert each category into a binary 0/1 feature.
// For the final dataset this produces 117 numerical inputs.
struct Encoder {
    vector<map<string, int>> positions;
    int dimension = 0;
    explicit Encoder(const vector<Row>& train) : positions(22) {
        for (int col = 0; col < 22; ++col) {
            set<string> categories;
            for (const auto& row : train) categories.insert(row.fields[col]);
            for (const auto& cat : categories) positions[col][cat] = dimension++;
        }
    }
    vector<Sample> transform(const vector<Row>& rows) const {
        vector<Sample> samples;
        samples.reserve(rows.size());
        for (const auto& row : rows) {
            vector<double> x(dimension, 0.0);
            for (int col = 0; col < 22; ++col) {
                auto it = positions[col].find(row.fields[col]);
                if (it != positions[col].end()) x[it->second] = 1.0;
            }
            samples.push_back({move(x), row.label == "p" ? 1 : 0});
        }
        return samples;
    }
};
// STEP 6: BUILD THE NEURAL NETWORK
// first = input-to-hidden weights; last = hidden-to-output weights.
// firstBias and lastBias store the bias terms.
// Final architecture: 117 inputs -> 4 hidden neurons -> 1 output.
struct FNN {
    vector<vector<double>> first;
    vector<double> firstBias, last;
    double lastBias;
    // PSEUDOCODE: allocate weights -> initialize them randomly -> zero biases.
// Fixed random seeds make repeated experiments reproducible.
    FNN(int inputs, int hidden, int seed)
        : first(hidden, vector<double>(inputs)),
          firstBias(hidden, 0.0), last(hidden), lastBias(0.0) {
        mt19937 rng(seed);
        normal_distribution<double> init(0.0, sqrt(2.0 / (inputs + hidden)));
        for (int h = 0; h < hidden; ++h) {
            for (int j = 0; j < inputs; ++j) first[h][j] = init(rng);
            last[h] = init(rng);
        }
    }
    // STEP 7: FORWARD PROPAGATION (the network makes a prediction)
    // PSEUDOCODE:
    // 1. For each hidden neuron: weighted sum of inputs + bias.
    // 2. Apply sigmoid to obtain each hidden activation.
    // 3. Combine hidden activations with output weights + output bias.
    // 4. Apply sigmoid again -> probability of poisonous (class 1).
    double predict(const vector<double>& x, vector<double>* hiddenOut = nullptr) const {
        vector<double> hidden(first.size());
        for (int h = 0; h < (int)first.size(); ++h) {
            double z = firstBias[h];
            for (int j = 0; j < (int)x.size(); ++j) z += first[h][j] * x[j];
            hidden[h] = sigmoid(z);
        }
        double z = lastBias;
        for (int h = 0; h < (int)hidden.size(); ++h) z += last[h] * hidden[h];
        if (hiddenOut) *hiddenOut = move(hidden);
        return sigmoid(z);
    }
    // STEP 8: BACKPROPAGATION + STOCHASTIC GRADIENT DESCENT
    // PSEUDOCODE: forward pass -> output error -> hidden-layer errors ->
    // update every weight and bias using learningRate * gradient.
    // Updates happen once per example, not once per whole dataset.
    // Single-example backpropagation / stochastic gradient descent.
    void update(const Sample& example, double lr) {
        vector<double> hidden;
        double p = predict(example.features, &hidden);
        // With sigmoid output and binary cross-entropy:
        // output error signal = predicted probability - correct label.
        double delta = p - example.label;
        vector<double> hd(hidden.size());
        // CHAIN RULE: pass the output error backward into the hidden layer.
        // hidden*(1-hidden) is the derivative of sigmoid.
        // Calculate these BEFORE changing last[] weights.
        for (int h = 0; h < (int)hidden.size(); ++h)
            hd[h] = delta * last[h] * hidden[h] * (1.0 - hidden[h]);
        // GRADIENT DESCENT: new weight = old weight - learningRate * gradient.
        for (int h = 0; h < (int)hidden.size(); ++h) {
            last[h] -= lr * delta * hidden[h];
            firstBias[h] -= lr * hd[h];
            for (int j = 0; j < (int)example.features.size(); ++j)
                first[h][j] -= lr * hd[h] * example.features[j];
        }
        lastBias -= lr * delta;
    }
};
// STEP 9: MEASURE ERROR
// Binary cross-entropy tells us how far predicted probabilities are from
// the true 0/1 labels. Lower loss generally means more confident correct
// predictions. It is distinct from accuracy.
double loss(const FNN& model, const vector<Sample>& samples) {
    double total = 0;
    for (const auto& sample : samples) {
        double p = clamp(model.predict(sample.features), 1e-12, 1.0 - 1e-12);
        total -= sample.label * log(p) + (1 - sample.label) * log(1 - p);
    }
    return total / samples.size();
}
// STEP 10: RUN THE WHOLE EXPERIMENT
// PSEUDOCODE: read CLI settings -> load -> split -> encode -> initialize ->
// train for N epochs -> predict on validation/test -> report metrics.
int main(int argc, char* argv[]) {
    try {
        string path = argc > 1 ? argv[1] : "data/mushroom.csv";
        int hidden = argc > 2 ? stoi(argv[2]) : 16;
        int epochs = argc > 3 ? stoi(argv[3]) : 50;
        double lr = argc > 4 ? stod(argv[4]) : 0.05;
        string mode = argc > 5 ? argv[5] : "validate";
        int seed = argc > 6 ? stoi(argv[6]) : 42;
        if (hidden < 1 || hidden > 1024 || epochs < 1 || lr <= 0 ||
            (mode != "validate" && mode != "test"))
            throw runtime_error("Usage: ./mushroom_fnn data/mushroom.csv HIDDEN EPOCHS LR validate|test [SEED]");

        auto rows = load(path);
        vector<Row> development, heldOutTest;
        project2Split(rows, development, heldOutTest);
        vector<Row> fitRows, evaluationRows;
        if (mode == "validate") {
            validationSplit(development, fitRows, evaluationRows);
        } else {
            fitRows = move(development);
            evaluationRows = move(heldOutTest);
        }
        // Fit the encoder strictly on the records being used for weight updates.
        Encoder encoder(fitRows);
        auto training = encoder.transform(fitRows);
        auto evaluation = encoder.transform(evaluationRows);

        FNN model(encoder.dimension, hidden, seed);
        mt19937 shuffleRng(seed + 1000);
        cout << fixed << setprecision(6);
        cout << "Mode: " << mode << " | Initialization seed: " << seed << "\n";
        cout << "Mushroom observations: " << rows.size() << "\n";
        cout << "Training: " << training.size() << " | "
             << (mode == "validate" ? "Validation: " : "Testing: ")
             << evaluation.size() << "\n";
        cout << "Encoded input features: " << encoder.dimension << "\n";
        cout << "Network: " << encoder.dimension << " -> " << hidden << " -> 1\n";
        cout << "Learning rate: " << lr << " | Epochs: " << epochs << "\n";
        auto start = chrono::steady_clock::now();
        // TRAINING LOOP: an epoch is one full pass through training data.
        // Shuffle examples, then call update() on each one.
        for (int epoch = 1; epoch <= epochs; ++epoch) {
            shuffle(training.begin(), training.end(), shuffleRng);
            for (const auto& sample : training) model.update(sample, lr);
            if (epoch == 1 || epoch % 10 == 0 || epoch == epochs)
                cout << "Epoch " << epoch << " | Training loss: "
                     << loss(model, training) << "\n";
        }
        auto stop = chrono::steady_clock::now();

        // STEP 11: EVALUATION
        // For each held-out example: predict -> apply 0.5 threshold ->
        // count correct/incorrect edible and poisonous predictions.
        int matrix[2][2] = {{0, 0}, {0, 0}};
        for (const auto& sample : evaluation)
            ++matrix[sample.label][model.predict(sample.features) >= 0.5 ? 1 : 0];
        int correct = matrix[0][0] + matrix[1][1];
        double accuracy = 100.0 * correct / evaluation.size();
        double trainingSeconds = chrono::duration<double>(stop - start).count();
        double evaluationLoss = loss(model, evaluation);
        cout << "\n" << (mode == "validate" ? "Validation" : "Test")
             << " confusion matrix (actual rows / predicted columns)\n";
        cout << "              e       p\n";
        cout << "Actual e: " << setw(7) << matrix[0][0] << setw(8) << matrix[0][1] << "\n";
        cout << "Actual p: " << setw(7) << matrix[1][0] << setw(8) << matrix[1][1] << "\n";
        cout << (mode == "validate" ? "Validation" : "Test")
             << " accuracy: " << accuracy
             << "% (" << correct << "/" << evaluation.size() << ")\n";
        cout << "Evaluation loss: " << evaluationLoss << "\n";
        cout << "Training elapsed seconds: " << trainingSeconds << "\n";
        // Machine-readable line for the automated experiment runner.
        cout << "RESULT," << mode << "," << hidden << "," << epochs << ","
             << lr << "," << seed << "," << training.size() << ","
             << evaluation.size() << "," << accuracy << "," << evaluationLoss
             << "," << trainingSeconds << "," << matrix[0][0] << ","
             << matrix[0][1] << "," << matrix[1][0] << ","
             << matrix[1][1] << "\n";
    } catch (const exception& e) {
        cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
