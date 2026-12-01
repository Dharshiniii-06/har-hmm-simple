"""Step 2: Preprocess features and split into subject-level sequences from scratch."""

from pathlib import Path
import numpy as np

from step1_load_data import load_har_dataset


def check_missing_values(X_train, X_test):
    """Verify there are no NaN or infinite values in the dataset."""
    train_bad = np.isnan(X_train).sum() + np.isinf(X_train).sum()
    test_bad = np.isnan(X_test).sum() + np.isinf(X_test).sum()
    if train_bad > 0 or test_bad > 0:
        raise ValueError(f"Found invalid values: train={train_bad}, test={test_bad}")


def standardize_features(X_train, X_test):
    """Zero-mean, unit-variance scaling using ONLY training statistics (no data leakage)."""
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    # Guard against division by zero if a feature is constant
    std[std == 0] = 1.0

    X_train_scaled = (X_train - mean) / std
    X_test_scaled = (X_test - mean) / std
    return X_train_scaled, X_test_scaled


def apply_pca_from_scratch(X_train, X_test, variance_to_keep=0.95):
    """Reduce correlated features using PCA computed directly with NumPy."""
    n_samples, n_features = X_train.shape
    if n_features <= 1 or n_samples <= 1:
        return X_train, X_test, n_features, 1.0

    # Center the data (already zero-mean after standardization, kept explicit for clarity)
    pca_mean = np.mean(X_train, axis=0)
    X_train_c = X_train - pca_mean
    X_test_c = X_test - pca_mean

    # Covariance matrix of training features
    cov_matrix = np.atleast_2d(np.cov(X_train_c, rowvar=False))

    # Eigenvectors and eigenvalues (eigh is for symmetric matrices and returns ascending order)
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

    # Sort descending so the most informative components come first
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.clip(eigenvalues[order], 0.0, None)
    eigenvectors = eigenvectors[:, order]

    total_var = float(np.sum(eigenvalues))
    if total_var <= 0.0:
        return X_train, X_test, n_features, 1.0

    # Pick the smallest number of components that explains >= variance_to_keep (e.g. 95%)
    explained_ratio = eigenvalues / total_var
    cumulative_ratio = np.cumsum(explained_ratio)
    n_components = int(np.searchsorted(cumulative_ratio, variance_to_keep) + 1)
    n_components = min(n_components, n_features, max(1, n_samples - 1))

    projection_matrix = eigenvectors[:, :n_components]
    X_train_pca = X_train_c @ projection_matrix
    X_test_pca = X_test_c @ projection_matrix

    kept_variance = float(cumulative_ratio[n_components - 1])
    return X_train_pca, X_test_pca, n_components, kept_variance


def group_sequences_by_subject(X, y, subjects):
    """Split rows into separate sequences per volunteer, preserving temporal order."""
    X_sequences = []
    y_sequences = []
    subject_ids = []

    # Preserve the original appearance order of subjects in the file
    seen = []
    for s in subjects:
        s_val = int(s) if isinstance(s, (int, np.integer)) else str(s)
        if s_val not in seen:
            seen.append(s_val)

    for subj in seen:
        mask = subjects == subj
        X_sequences.append(X[mask])
        y_sequences.append(y[mask])
        subject_ids.append(subj)

    return X_sequences, y_sequences, subject_ids


def preprocess_dataset(raw_data, variance_to_keep=0.95, use_pca=True):
    """Run all preprocessing steps and return sequence lists ready for the HMM."""
    X_train = np.asarray(raw_data["X_train"], dtype=float)
    X_test = np.asarray(raw_data["X_test"], dtype=float)
    if X_train.ndim == 1:
        X_train = X_train.reshape(-1, 1)
    if X_test.ndim == 1:
        X_test = X_test.reshape(-1, 1)

    # 1. Check data quality
    check_missing_values(X_train, X_test)

    # 2. Scale features
    X_train_scaled, X_test_scaled = standardize_features(X_train, X_test)

    # 3. Reduce dimensionality if requested and helpful (> 8 features)
    if use_pca and X_train_scaled.shape[1] > 8 and variance_to_keep < 1.0:
        X_train_out, X_test_out, n_components, kept_variance = apply_pca_from_scratch(
            X_train_scaled, X_test_scaled, variance_to_keep=variance_to_keep
        )
    else:
        X_train_out = X_train_scaled
        X_test_out = X_test_scaled
        n_components = X_train_scaled.shape[1]
        kept_variance = 1.0

    # 4. Split by participant boundaries so HMM transitions never cross between people
    train_X_seqs, train_y_seqs, train_subjects = group_sequences_by_subject(
        X_train_out, raw_data["y_train"], raw_data["subject_train"]
    )
    test_X_seqs, test_y_seqs, test_subjects = group_sequences_by_subject(
        X_test_out, raw_data["y_test"], raw_data["subject_test"]
    )

    return {
        "train_X_seqs": train_X_seqs,
        "train_y_seqs": train_y_seqs,
        "train_subjects": train_subjects,
        "test_X_seqs": test_X_seqs,
        "test_y_seqs": test_y_seqs,
        "test_subjects": test_subjects,
        "activity_names": raw_data["activity_names"],
        "n_components": n_components,
        "kept_variance": kept_variance,
    }


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    raw = load_har_dataset(base_dir / "data")
    processed = preprocess_dataset(raw, variance_to_keep=0.95)

    print("=== Step 2: Preprocessing Complete ===")
    print(f"Reduced features : 561 -> {processed['n_components']} ({processed['kept_variance']*100:.2f}% variance kept)")
    print(f"Train sequences  : {len(processed['train_X_seqs'])} subjects")
    print(f"Test sequences   : {len(processed['test_X_seqs'])} subjects")
    print(f"First train seq  : X={processed['train_X_seqs'][0].shape}, y={processed['train_y_seqs'][0].shape}")
    print(f"First test seq   : X={processed['test_X_seqs'][0].shape}, y={processed['test_y_seqs'][0].shape}")
