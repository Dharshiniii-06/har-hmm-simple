"""Step 1: Download UCI HAR (if needed), convert to CSV, and load from CSV files."""

from pathlib import Path
import urllib.request
import zipfile
import numpy as np
import pandas as pd


DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/240/"
    "human+activity+recognition+using+smartphones.zip"
)

ACTIVITY_ORDER = [
    "Walking",
    "Walking Upstairs",
    "Walking Downstairs",
    "Sitting",
    "Standing",
    "Laying",
]


def download_dataset_if_missing(data_dir):
    """Download and extract the UCI HAR Dataset if it is not already present."""
    data_path = Path(data_dir)
    dataset_path = data_path / "UCI HAR Dataset"

    if (dataset_path / "train" / "X_train.txt").exists():
        return dataset_path

    data_path.mkdir(parents=True, exist_ok=True)
    outer_zip = data_path / "uci_har.zip"

    print(f"Downloading UCI HAR Dataset to {outer_zip} ...")
    urllib.request.urlretrieve(DATASET_URL, outer_zip)

    with zipfile.ZipFile(outer_zip, "r") as zf:
        zf.extractall(data_path)

    inner_zip = data_path / "UCI HAR Dataset.zip"
    if inner_zip.exists():
        with zipfile.ZipFile(inner_zip, "r") as zf:
            zf.extractall(data_path)
        inner_zip.unlink()

    if outer_zip.exists():
        outer_zip.unlink()

    return dataset_path


def load_activity_labels(dataset_path):
    """Read activity_labels.txt and return a dict mapping 1..6 -> clean activity name."""
    label_map = {}
    labels_file = dataset_path / "activity_labels.txt"
    with open(labels_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                label_id = int(parts[0])
                label_map[label_id] = parts[1].replace("_", " ").title()
    return label_map


def load_feature_names(dataset_path):
    """Read features.txt and return 561 unique feature column names."""
    features = []
    seen = {}
    features_file = dataset_path / "features.txt"
    with open(features_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2:
                base_name = parts[1]
                count = seen.get(base_name, 0) + 1
                seen[base_name] = count
                col_name = base_name if count == 1 else f"{base_name}__{count}"
                features.append(col_name)
    return features


def export_uci_to_csv(dataset_path, csv_dir):
    """Convert raw UCI HAR .txt splits into clean train.csv and test.csv files."""
    csv_path = Path(csv_dir)
    train_csv = csv_path / "train.csv"
    test_csv = csv_path / "test.csv"

    if train_csv.exists() and test_csv.exists():
        return train_csv, test_csv

    csv_path.mkdir(parents=True, exist_ok=True)
    feature_names = load_feature_names(dataset_path)
    label_map = load_activity_labels(dataset_path)

    for split_name, out_file in [("train", train_csv), ("test", test_csv)]:
        X = np.loadtxt(dataset_path / split_name / f"X_{split_name}.txt")
        y = np.loadtxt(dataset_path / split_name / f"y_{split_name}.txt", dtype=int)
        subj = np.loadtxt(dataset_path / split_name / f"subject_{split_name}.txt", dtype=int)

        df = pd.DataFrame(X, columns=feature_names)
        df["subject"] = subj
        df["Activity"] = [label_map[int(code)] for code in y]
        df.to_csv(out_file, index=False)

    return train_csv, test_csv


def load_har_dataset(data_dir="data"):
    """Ensure train.csv and test.csv exist, then load the HAR dataset from CSV."""
    data_path = Path(data_dir)
    csv_dir = data_path / "csv"
    train_csv = csv_dir / "train.csv"
    test_csv = csv_dir / "test.csv"

    if not (train_csv.exists() and test_csv.exists()):
        dataset_path = download_dataset_if_missing(data_path)
        train_csv, test_csv = export_uci_to_csv(dataset_path, csv_dir)

    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    feature_names = [c for c in train_df.columns if c not in ("subject", "Activity")]
    X_train = train_df[feature_names].to_numpy(dtype=float)
    X_test = test_df[feature_names].to_numpy(dtype=float)

    subject_train = train_df["subject"].to_numpy(dtype=int)
    subject_test = test_df["subject"].to_numpy(dtype=int)

    activity_names = list(ACTIVITY_ORDER)
    label_to_idx = {name: idx for idx, name in enumerate(activity_names)}
    y_train = np.array([label_to_idx[val] for val in train_df["Activity"]], dtype=int)
    y_test = np.array([label_to_idx[val] for val in test_df["Activity"]], dtype=int)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "subject_train": subject_train,
        "X_test": X_test,
        "y_test": y_test,
        "subject_test": subject_test,
        "activity_names": activity_names,
        "feature_names": feature_names,
        "train_csv": str(train_csv),
        "test_csv": str(test_csv),
    }


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    data = load_har_dataset(base_dir / "data")

    print("=== Step 1: Dataset Loaded from CSV ===")
    print("Train CSV     :", data["train_csv"])
    print("Test CSV      :", data["test_csv"])
    print("X_train shape :", data["X_train"].shape)
    print("y_train shape :", data["y_train"].shape)
    print("X_test shape  :", data["X_test"].shape)
    print("y_test shape  :", data["y_test"].shape)
    print("Total features:", len(data["feature_names"]))
    print("Activities    :", data["activity_names"])
    print("Train subjects:", np.unique(data["subject_train"]))
    print("Test subjects :", np.unique(data["subject_test"]))
