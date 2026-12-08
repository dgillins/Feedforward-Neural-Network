"""Download and validate the official UCI Mushroom dataset.

Usage:
    python3 scripts/prepare_mushroom.py

This first preparation stage converts the original class-first data file to a
class-last categorical CSV. One-hot encoding and splitting will be performed
separately so that category mappings can be fitted on training data only.
"""

from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO
import csv

RAW = Path("data/agaricus-lepiota.data")
OUTPUT = Path("data/mushroom.csv")
UCI_ZIP = "https://archive.ics.uci.edu/static/public/73/mushroom.zip"

def obtain_source():
    if RAW.exists():
        print(f"Reusing existing source: {RAW}")
        return
    print(f"Downloading dataset from UCI: {UCI_ZIP}")
    try:
        with urlopen(UCI_ZIP, timeout=30) as response:
            data = response.read()
        with ZipFile(BytesIO(data)) as archive:
            matches = [name for name in archive.namelist()
                       if name.endswith("agaricus-lepiota.data")]
            if not matches:
                raise ValueError("The UCI ZIP did not contain agaricus-lepiota.data")
            RAW.parent.mkdir(parents=True, exist_ok=True)
            RAW.write_bytes(archive.read(matches[0]))
    except Exception as exc:
        raise SystemExit(
            "Could not download from UCI. Manually download agaricus-lepiota.data "
            "from https://archive.ics.uci.edu/dataset/73/mushroom and put it "
            f"in data/, then rerun. Details: {exc}"
        ) from exc

def main():
    obtain_source()
    converted = []
    with RAW.open(newline="") as handle:
        for number, row in enumerate(csv.reader(handle), start=1):
            if len(row) != 23:
                raise ValueError(f"Row {number}: expected 23 columns, found {len(row)}")
            label, *features = (value.strip() for value in row)
            if label not in ("e", "p"):
                raise ValueError(f"Row {number}: invalid label {label!r}")
            converted.append(features + [label])

    if len(converted) != 8124:
        raise ValueError(f"Expected 8124 examples, found {len(converted)}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([f"feature_{i}" for i in range(1, 23)] + ["class"])
        writer.writerows(converted)
    edible = sum(row[-1] == "e" for row in converted)
    poisonous = sum(row[-1] == "p" for row in converted)
    print(f"Created: {OUTPUT}")
    print(f"Examples: {len(converted)}")
    print("Categorical features: 22")
    print(f"Edible: {edible}")
    print(f"Poisonous: {poisonous}")
    print("Next step: training-only one-hot encoding and neural-network evaluation.")

if __name__ == "__main__":
    main()
