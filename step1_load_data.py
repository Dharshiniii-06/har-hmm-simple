"""Step 1: Download (if needed) and load the UCI HAR Dataset using simple Python."""

from pathlib import Path
import urllib.request
import zipfile
import numpy as np


DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/240/"
    "human+activity+recognition+using+smartphones.zip"
)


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

    # The UCI archive contains an inner zip ("UCI HAR Dataset.zip")
    inner_zip = data_path / "UCI HAR Dataset.zip"
    if inner_zip.exists():
        with zipfile.ZipFile(inner_zip, "r") as zf:
            zf.extractall(data_path)
        inner_zip.unlink()

    if outer_zip.exists():
        outer_zip.unlink()

    return dataset_path


def load_activity_labels(dataset_path):
    """Read activity_labels.txt and return a list of 6 activity names (0-indexed)."""
    labels = []
    labels_file = dataset_path / "activity_labels.txt"
    with open(labels_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                # Convert "WALKING_UPSTAIRS" -> "Walking Upstairs"
                name = parts[1].replace("_", " ").title()
                labels.append(name)
    return labels


def load_feature_names(dataset_path):
    """Read features.txt and return the list of 561 sensor feature names."""
    features = []
    features_file = dataset_path / "features.txt"
    with open(features_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2:
                features.append(parts[1])
    return features


def load_har_dataset(data_dir="data"):
    """Load training and testing splits, subject IDs, and metadata."""
    dataset_path = download_dataset_if_missing(data_dir)

    # Load sensor features (rows = 2.56s windows, cols = 561 features)
    X_train = np.loadtxt(dataset_path / "train" / "X_train.txt")
    X_test = np.loadtxt(dataset_path / "test" / "X_test.txt")

    # Load labels and convert from 1..6 to 0..5 so they work as Python list/array indices
    y_train = np.loadtxt(dataset_path / "train" / "y_train.txt", dtype=int) - 1
    y_test = np.loadtxt(dataset_path / "test" / "y_test.txt", dtype=int) - 1

    # Load participant/subject IDs so we never mix sequences across different people
    subject_train = np.loadtxt(dataset_path / "train" / "subject_train.txt", dtype=int)
    subject_test = np.loadtxt(dataset_path / "test" / "subject_test.txt", dtype=int)

    activity_names = load_activity_labels(dataset_path)
    feature_names = load_feature_names(dataset_path)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "subject_train": subject_train,
        "X_test": X_test,
        "y_test": y_test,
        "subject_test": subject_test,
        "activity_names": activity_names,
        "feature_names": feature_names,
    }


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    data = load_har_dataset(base_dir / "data")

    print("=== Step 1: Dataset Loaded ===")
    print("X_train shape :", data["X_train"].shape)
    print("y_train shape :", data["y_train"].shape)
    print("X_test shape  :", data["X_test"].shape)
    print("y_test shape  :", data["y_test"].shape)
    print("Total features:", len(data["feature_names"]))
    print("Activities    :", data["activity_names"])
    print("Train subjects:", np.unique(data["subject_train"]))
    print("Test subjects :", np.unique(data["subject_test"]))
