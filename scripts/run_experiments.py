"""Run validation-only FNN parameter sweeps with independent measurements.

Run from repository root:
    python3 scripts/run_experiments.py

All configurations are chosen using validation data only. The original
Project 2 test partition is not touched by this script.
"""
import csv
import statistics
import subprocess
from pathlib import Path

PROGRAM = "./mushroom_fnn"
DATASET = "data/mushroom.csv"
RESULT_DIR = Path("results")
SEEDS = [42, 43, 44, 45, 46]

# One-factor-at-a-time experiments relative to the 16/50/0.05 baseline.
CONFIGS = (
    [("hidden_neurons", h, h, 50, 0.05) for h in [4, 8, 16, 32]]
    + [("learning_rate", rate, 16, 50, rate) for rate in [0.001, 0.01, 0.05, 0.1]]
    + [("epochs", count, 16, count, 0.05) for count in [10, 25, 50, 100]]
)
FIELDS = [
    "experiment", "value", "hidden", "epochs", "learning_rate", "seed",
    "train_count", "validation_count", "accuracy_pct", "validation_loss",
    "training_seconds", "actual_e_pred_e", "actual_e_pred_p",
    "actual_p_pred_e", "actual_p_pred_p", "process_seconds", "peak_rss_kb",
]

def run_one(experiment, value, hidden, epochs, lr, seed):
    cmd = [
        "/usr/bin/time", "-f", "RESOURCE,%e,%M",
        PROGRAM, DATASET, str(hidden), str(epochs), str(lr),
        "validate", str(seed),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    results = [line for line in proc.stdout.splitlines() if line.startswith("RESULT,")]
    resources = [line for line in proc.stderr.splitlines() if line.startswith("RESOURCE,")]
    if len(results) != 1 or len(resources) != 1:
        raise ValueError(f"Missing result or resource line for {cmd}:\n{proc.stdout}\n{proc.stderr}")
    entries = results[0].split(",")
    # RESULT,mode,hidden,epochs,lr,seed,train,validation,accuracy,loss,
    # training_seconds,TN,FP,FN,TP
    if len(entries) != 15 or entries[1] != "validate":
        raise ValueError(f"Unexpected result format: {results[0]}")
    times = resources[0].split(",")
    return dict(zip(FIELDS, [
        experiment, value, hidden, epochs, lr, seed,
        int(entries[6]), int(entries[7]), float(entries[8]),
        float(entries[9]), float(entries[10]), *map(int, entries[11:15]),
        float(times[1]), int(times[2]),
    ]))

def main():
    if not Path(PROGRAM).exists():
        raise SystemExit("Compile first: g++ -std=c++17 -O2 mushroom_fnn.cpp -o mushroom_fnn")
    if not Path(DATASET).exists():
        raise SystemExit("Prepare data first: python3 scripts/prepare_mushroom.py")
    if not Path("/usr/bin/time").exists():
        raise SystemExit("GNU time missing; install with: sudo apt-get install time")
    RESULT_DIR.mkdir(exist_ok=True)
    records = []
    total = len(CONFIGS) * len(SEEDS)
    for experiment, value, hidden, epochs, lr in CONFIGS:
        for seed in SEEDS:
            row = run_one(experiment, value, hidden, epochs, lr, seed)
            records.append(row)
            print(f"[{len(records):02d}/{total}] {experiment}={value} seed={seed}"
                  f" | accuracy={row['accuracy_pct']:.4f}%"
                  f" | training={row['training_seconds']:.3f}s"
                  f" | peak={row['peak_rss_kb']} KB", flush=True)
    with (RESULT_DIR / "fnn_parameter_runs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)

    summary_fields = [
        "experiment", "value", "hidden", "epochs", "learning_rate",
        "runs", "mean_accuracy_pct", "sd_accuracy_pct", "mean_validation_loss",
        "mean_training_seconds", "mean_process_seconds", "mean_peak_rss_kb",
    ]
    summaries = []
    for experiment, value, hidden, epochs, lr in CONFIGS:
        subset = [r for r in records if r["experiment"] == experiment and r["value"] == value]
        acc = [r["accuracy_pct"] for r in subset]
        summaries.append({
            "experiment": experiment, "value": value, "hidden": hidden,
            "epochs": epochs, "learning_rate": lr, "runs": len(subset),
            "mean_accuracy_pct": statistics.mean(acc),
            "sd_accuracy_pct": statistics.stdev(acc) if len(acc) > 1 else 0,
            "mean_validation_loss": statistics.mean(r["validation_loss"] for r in subset),
            "mean_training_seconds": statistics.mean(r["training_seconds"] for r in subset),
            "mean_process_seconds": statistics.mean(r["process_seconds"] for r in subset),
            "mean_peak_rss_kb": statistics.mean(r["peak_rss_kb"] for r in subset),
        })
    with (RESULT_DIR / "fnn_parameter_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summaries)

    print("\nSUMMARY (validation only)")
    for row in summaries:
        print(f"{row['experiment']:>14} {str(row['value']):>6} |"
              f" accuracy={row['mean_accuracy_pct']:.4f}%"
              f" | loss={row['mean_validation_loss']:.6f}"
              f" | train={row['mean_training_seconds']:.3f}s"
              f" | peak={row['mean_peak_rss_kb']:.0f} KB")
    print("\nSaved results/fnn_parameter_runs.csv and results/fnn_parameter_summary.csv")
    print("Original held-out test data was not used in this parameter sweep.")

if __name__ == "__main__":
    main()
