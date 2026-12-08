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

struct Row {
    vector<string> fields;
    string label;
};
struct Sample {
    vector<double> features;
    int label; // e = 0, p = 1
};
double sigmoid(double z) {
    if (z >= 0) return 1.0 / (1.0 + exp(-z));
    double e = exp(z);
    return e / (1.0 + e);
}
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
struct FNN {
    vector<vector<double>> first;
    vector<double> firstBias, last;
    double lastBias;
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
    // Single-example backpropagation / stochastic gradient descent.
    void update(const Sample& example, double lr) {
        vector<double> hidden;
        double p = predict(example.features, &hidden);
        double delta = p - example.label;
        vector<double> hd(hidden.size());
        for (int h = 0; h < (int)hidden.size(); ++h)
            hd[h] = delta * last[h] * hidden[h] * (1.0 - hidden[h]);
        for (int h = 0; h < (int)hidden.size(); ++h) {
            last[h] -= lr * delta * hidden[h];
            firstBias[h] -= lr * hd[h];
            for (int j = 0; j < (int)example.features.size(); ++j)
                first[h][j] -= lr * hd[h] * example.features[j];
        }
        lastBias -= lr * delta;
    }
};
double loss(const FNN& model, const vector<Sample>& samples) {
    double total = 0;
    for (const auto& sample : samples) {
        double p = clamp(model.predict(sample.features), 1e-12, 1.0 - 1e-12);
        total -= sample.label * log(p) + (1 - sample.label) * log(1 - p);
    }
    return total / samples.size();
}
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
        for (int epoch = 1; epoch <= epochs; ++epoch) {
            shuffle(training.begin(), training.end(), shuffleRng);
            for (const auto& sample : training) model.update(sample, lr);
            if (epoch == 1 || epoch % 10 == 0 || epoch == epochs)
                cout << "Epoch " << epoch << " | Training loss: "
                     << loss(model, training) << "\n";
        }
        auto stop = chrono::steady_clock::now();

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
