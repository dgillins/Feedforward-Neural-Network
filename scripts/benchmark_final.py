"""Benchmark the selected FNN configuration in five separate processes.

From repository root:
  python3 scripts/benchmark_final.py

Only resource performance is averaged across these runs. The model is
deterministically retrained with seed 42 on the same training/test split;
these are not five independently held-out accuracy evaluations.
"""
import csv
import statistics
import subprocess
from pathlib import Path

BINARY = Path("./mushroom_fnn")
DATA = Path("data/mushroom.csv")
OUTDIR = Path("results")
N = 5

def main():
    if not Path("mushroom_fnn").is_file():
        raise SystemExit("Compile first: g++ -std=c++17 -O2 mushroom_fnn.cpp -o mushroom_fnn")
    if not DATA.is_file():
        raise SystemExit("Dataset missing: python3 scripts/prepare_mushroom.py")
    if not Path("/usr/bin/time").exists():
        raise SystemExit("Install GNU time first: sudo apt-get install -y time")
    OUTDIR.mkdir(exist_ok=True)
    rows = []
    for i in range(1, N + 1):
        cmd = [
            "/usr/bin/time", "-f", "RESOURCE,%e,%M",
            "./mushroom_fnn", str(DATA), "4", "10", "0.05", "test", "42",
        ]
        run = subprocess.run(cmd, capture_output=True, text=True, check=True)
        metrics = [line for line in run.stdout.splitlines() if line.startswith("RESULT,")]
        resources = [line for line in run.stderr.splitlines() if line.startswith("RESOURCE,")]
        if len(metrics) != 1 or len(resources) != 1:
            raise RuntimeError(f"Unexpected run output:\n{run.stdout}\n{run.stderr}")
        parts = metrics[0].split(",")
        resource_parts = resources[0].split(",")
        if len(parts) != 15 or len(resource_parts) != 3 or parts[1] != "test":
            raise RuntimeError(f"Invalid benchmark record: {metrics[0]}")
        row = {
            "run": i, "hidden": 4, "epochs": 10, "learning_rate": 0.05,
            "seed": 42, "train_count": int(parts[6]), "test_count": int(parts[7]),
            "test_accuracy_pct": float(parts[8]), "test_loss": float(parts[9]),
            "training_seconds": float(parts[10]),
            "process_seconds": float(resource_parts[1]),
            "peak_rss_kb": int(resource_parts[2]),
            "actual_e_pred_e": int(parts[11]),
            "actual_e_pred_p": int(parts[12]),
            "actual_p_pred_e": int(parts[13]),
            "actual_p_pred_p": int(parts[14]),
        }
        rows.append(row)
        print(f"Run {i}/{N}: accuracy {row['test_accuracy_pct']:.4f}% | "
              f"training {row['training_seconds']:.4f}s | "
              f"process {row['process_seconds']:.3f}s | "
              f"peak memory {row['peak_rss_kb']} KB", flush=True)

    path = OUTDIR / "fnn_final_benchmark_runs.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\nFINAL BENCHMARK SUMMARY (5 runs)")
    for field, label, unit in [
        ("test_accuracy_pct", "Test accuracy", "%"),
        ("training_seconds", "Training time", " s"),
        ("process_seconds", "Total process time", " s"),
        ("peak_rss_kb", "Peak memory", " KB"),
    ]:
        values = [row[field] for row in rows]
        print(f"Mean {label}: {statistics.mean(values):.4f}{unit}")
    print(f"Saved: {path}")
    print("Note: identical training/test split and seed in each run.")

if __name__ == "__main__":
    main()
