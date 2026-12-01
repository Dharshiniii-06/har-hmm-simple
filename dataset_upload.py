"""Helpers for parsing user-uploaded HAR datasets (ZIP or CSV) in the Streamlit UI."""

from pathlib import Path
import tempfile
import zipfile
import numpy as np
import pandas as pd


def _find_file(root_dir, filename):
    """Find a file anywhere under root_dir, ignoring __MACOSX metadata folders."""
    for path in Path(root_dir).rglob(filename):
        if "__MACOSX" not in path.parts and path.is_file():
            return path
    return None


def _clean_activity_label(raw_label):
    """Format raw activity names cleanly (e.g. WALKING_UPSTAIRS -> Walking Upstairs)."""
    text = str(raw_label).strip()
    return text.replace("_", " ").title() if "_" in text or text.isupper() else text


def load_dataset_from_zip(uploaded_zip_bytes):
    """Parse a UCI-HAR-style ZIP archive uploaded by the user."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        zip_path = tmp_path / "uploaded.zip"
        zip_path.write_bytes(uploaded_zip_bytes)

        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_path)

        # Handle nested UCI zip archives if the user uploaded the outer UCI zip
        inner_zip = _find_file(tmp_path, "UCI HAR Dataset.zip")
        if inner_zip is not None:
            with zipfile.ZipFile(inner_zip, "r") as zf:
                zf.extractall(tmp_path)

        x_train_path = _find_file(tmp_path, "X_train.txt")
        y_train_path = _find_file(tmp_path, "y_train.txt")
        x_test_path = _find_file(tmp_path, "X_test.txt")
        y_test_path = _find_file(tmp_path, "y_test.txt")

        if not all([x_train_path, y_train_path, x_test_path, y_test_path]):
            raise ValueError(
                "ZIP archive must contain X_train.txt, y_train.txt, X_test.txt, and y_test.txt."
            )

        X_train = np.loadtxt(x_train_path, dtype=float)
        X_test = np.loadtxt(x_test_path, dtype=float)
        y_train_raw = np.loadtxt(y_train_path, dtype=int)
        y_test_raw = np.loadtxt(y_test_path, dtype=int)

        subj_train_path = _find_file(tmp_path, "subject_train.txt")
        subj_test_path = _find_file(tmp_path, "subject_test.txt")
        subject_train = (
            np.loadtxt(subj_train_path, dtype=int)
            if subj_train_path is not None
            else np.ones(len(X_train), dtype=int)
        )
        subject_test = (
            np.loadtxt(subj_test_path, dtype=int)
            if subj_test_path is not None
            else np.ones(len(X_test), dtype=int)
        )

        # Map labels consistently to 0..K-1
        labels_path = _find_file(tmp_path, "activity_labels.txt")
        label_map = {}
        if labels_path is not None:
            with open(labels_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split(maxsplit=1)
                    if len(parts) == 2:
                        label_map[int(parts[0])] = _clean_activity_label(parts[1])

        unique_ids = sorted(set(y_train_raw.tolist()) | set(y_test_raw.tolist()))
        id_to_idx = {val: idx for idx, val in enumerate(unique_ids)}
        y_train = np.array([id_to_idx[v] for v in y_train_raw], dtype=int)
        y_test = np.array([id_to_idx[v] for v in y_test_raw], dtype=int)
        activity_names = [label_map.get(val, f"Activity {val}") for val in unique_ids]

        features_path = _find_file(tmp_path, "features.txt")
        if features_path is not None:
            feature_names = []
            with open(features_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split(maxsplit=1)
                    if len(parts) == 2:
                        feature_names.append(parts[1])
        else:
            n_feats = X_train.shape[1] if X_train.ndim == 2 else 1
            feature_names = [f"feature_{i + 1}" for i in range(n_feats)]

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


def detect_csv_columns(df):
    """Guess likely activity label and subject ID columns from a DataFrame."""
    cols = list(df.columns)
    lower_map = {str(c).strip().lower(): c for c in cols}

    label_col = None
    for candidate in ("activity", "label", "class", "target", "y", "activity_name"):
        if candidate in lower_map:
            label_col = lower_map[candidate]
            break
    if label_col is None:
        # Fallback: first non-numeric column or the very last column
        non_num = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c])]
        label_col = non_num[-1] if non_num else cols[-1]

    subject_col = None
    for candidate in ("subject", "subject_id", "user", "user_id", "participant", "person"):
        if candidate in lower_map and lower_map[candidate] != label_col:
            subject_col = lower_map[candidate]
            break

    return label_col, subject_col


def load_dataset_from_csvs(train_df, test_df, label_col, subject_col=None):
    """Build train/test arrays from uploaded CSV DataFrames while keeping sequences intact."""
    if label_col not in train_df.columns:
        raise ValueError(f"Label column '{label_col}' not found in uploaded CSV.")

    # Auto-split if user uploaded a single combined CSV
    if test_df is None:
        if subject_col and subject_col in train_df.columns:
            unique_subjects = list(dict.fromkeys(train_df[subject_col].tolist()))
            if len(unique_subjects) >= 2:
                split_idx = max(1, int(round(len(unique_subjects) * 0.7)))
                train_subjs = set(unique_subjects[:split_idx])
                mask_train = train_df[subject_col].isin(train_subjs)
                df_train = train_df[mask_train].copy()
                df_test = train_df[~mask_train].copy()
            else:
                split_row = max(1, int(len(train_df) * 0.7))
                df_train = train_df.iloc[:split_row].copy()
                df_test = train_df.iloc[split_row:].copy()
        else:
            split_row = max(1, int(len(train_df) * 0.7))
            df_train = train_df.iloc[:split_row].copy()
            df_test = train_df.iloc[split_row:].copy()
    else:
        if label_col not in test_df.columns:
            raise ValueError(f"Label column '{label_col}' not found in Test CSV.")
        df_train = train_df.copy()
        df_test = test_df.copy()

    if len(df_train) == 0 or len(df_test) == 0:
        raise ValueError("Train and test splits must both contain at least 1 row.")

    # Identify numeric feature columns shared by both train and test
    excluded = {label_col}
    if subject_col:
        excluded.add(subject_col)

    feature_cols = [
        c
        for c in df_train.columns
        if c not in excluded
        and c in df_test.columns
        and pd.api.types.is_numeric_dtype(df_train[c])
        and pd.api.types.is_numeric_dtype(df_test[c])
    ]
    if not feature_cols:
        raise ValueError("No shared numeric sensor feature columns found in the uploaded CSV(s).")

    # Drop rows with NaNs in required columns
    req_cols = feature_cols + [label_col] + ([subject_col] if subject_col else [])
    df_train = df_train.dropna(subset=req_cols)
    df_test = df_test.dropna(subset=req_cols)

    X_train = df_train[feature_cols].to_numpy(dtype=float)
    X_test = df_test[feature_cols].to_numpy(dtype=float)

    # Encode labels consistently (preserving UCI order if standard names appear)
    raw_train_labels = df_train[label_col].tolist()
    raw_test_labels = df_test[label_col].tolist()

    # Keep natural order of unique labels, or numeric sort if integers
    all_raw = list(dict.fromkeys(raw_train_labels + raw_test_labels))
    if all(isinstance(x, (int, np.integer)) for x in all_raw):
        all_raw = sorted(all_raw)

    # Prefer canonical UCI activity order if all labels match UCI names
    uci_order = [
        "WALKING",
        "WALKING_UPSTAIRS",
        "WALKING_DOWNSTAIRS",
        "SITTING",
        "STANDING",
        "LAYING",
    ]
    upper_set = {str(x).strip().upper().replace(" ", "_") for x in all_raw}
    if upper_set.issubset(set(uci_order)):
        all_raw = sorted(
            all_raw,
            key=lambda x: uci_order.index(str(x).strip().upper().replace(" ", "_")),
        )

    label_to_idx = {val: idx for idx, val in enumerate(all_raw)}
    y_train = np.array([label_to_idx[v] for v in raw_train_labels], dtype=int)
    y_test = np.array([label_to_idx[v] for v in raw_test_labels], dtype=int)
    activity_names = [_clean_activity_label(v) for v in all_raw]

    if subject_col and subject_col in df_train.columns and subject_col in df_test.columns:
        subject_train = df_train[subject_col].to_numpy()
        subject_test = df_test[subject_col].to_numpy()
    else:
        subject_train = np.ones(len(df_train), dtype=int)
        subject_test = np.ones(len(df_test), dtype=int)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "subject_train": subject_train,
        "X_test": X_test,
        "y_test": y_test,
        "subject_test": subject_test,
        "activity_names": activity_names,
        "feature_names": [str(c) for c in feature_cols],
    }
