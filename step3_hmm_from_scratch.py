"""Step 3: Supervised Gaussian HMM and Viterbi Decoder built from scratch."""

from pathlib import Path
import numpy as np

from step1_load_data import load_har_dataset
from step2_preprocess import preprocess_dataset


def estimate_initial_probabilities(label_sequences, n_states, smoothing=1.0):
    """Estimate pi[i] = P(S_1 = i), the probability a sequence starts in state i."""
    counts = np.full(n_states, smoothing, dtype=float)
    for y_seq in label_sequences:
        first_state = y_seq[0]
        counts[first_state] += 1.0
    pi = counts / np.sum(counts)
    return pi


def estimate_transition_matrix(label_sequences, n_states, smoothing=1.0):
    """Estimate A[i, j] = P(S_t = j | S_{t-1} = i) within each subject sequence."""
    counts = np.full((n_states, n_states), smoothing, dtype=float)
    for y_seq in label_sequences:
        for t in range(len(y_seq) - 1):
            curr_state = y_seq[t]
            next_state = y_seq[t + 1]
            counts[curr_state, next_state] += 1.0

    # Normalize every row so each row's transition probabilities sum to 1.0
    row_sums = np.sum(counts, axis=1, keepdims=True)
    A = counts / row_sums
    return A


def estimate_gaussian_emissions(feature_sequences, label_sequences, n_states, reg_covar=1e-2):
    """Estimate Gaussian mean and regularized covariance matrix for each activity state."""
    X_all = np.vstack(feature_sequences)
    y_all = np.concatenate(label_sequences)
    n_features = X_all.shape[1]

    means = []
    covs = []
    inv_covs = []
    log_dets = []

    for state in range(n_states):
        X_state = X_all[y_all == state]
        if len(X_state) == 0:
            raise ValueError(
                f"No training samples found for activity index {state}. "
                "Please ensure every activity class appears in the training split."
            )
        mean = np.mean(X_state, axis=0)
        if len(X_state) == 1:
            cov = reg_covar * np.eye(n_features)
        else:
            cov = np.atleast_2d(np.cov(X_state, rowvar=False)) + reg_covar * np.eye(n_features)

        # Precompute determinant and inverse so Viterbi decoding is clean and fast
        sign, log_det = np.linalg.slogdet(cov)
        if sign <= 0:
            raise ValueError(f"Covariance matrix for state {state} is not positive definite.")
        inv_cov = np.linalg.inv(cov)

        means.append(mean)
        covs.append(cov)
        inv_covs.append(inv_cov)
        log_dets.append(log_det)

    return {
        "means": np.array(means),
        "covs": np.array(covs),
        "inv_covs": np.array(inv_covs),
        "log_dets": np.array(log_dets),
    }


def compute_log_emission_probs(X_seq, emissions):
    """Compute log P(O_t | S_t = j) for every time step t and state j."""
    T, D = X_seq.shape
    means = emissions["means"]
    inv_covs = emissions["inv_covs"]
    log_dets = emissions["log_dets"]
    n_states = len(means)

    log_B = np.zeros((T, n_states), dtype=float)
    const_term = D * np.log(2.0 * np.pi)

    for j in range(n_states):
        diff = X_seq - means[j]
        # Squared Mahalanobis distance: (x - mu)^T * Sigma^-1 * (x - mu) for each row
        mahalanobis = np.sum((diff @ inv_covs[j]) * diff, axis=1)
        log_B[:, j] = -0.5 * (const_term + log_dets[j] + mahalanobis)

    return log_B


def train_hmm(train_X_seqs, train_y_seqs, n_states, reg_covar=1e-2, smoothing=1.0):
    """Train the HMM lambda = (A, B, pi) using supervised parameter estimation."""
    pi = estimate_initial_probabilities(train_y_seqs, n_states, smoothing=smoothing)
    A = estimate_transition_matrix(train_y_seqs, n_states, smoothing=smoothing)
    emissions = estimate_gaussian_emissions(train_X_seqs, train_y_seqs, n_states, reg_covar)

    return {
        "n_states": n_states,
        "pi": pi,
        "A": A,
        "log_pi": np.log(np.clip(pi, 1e-12, None)),
        "log_A": np.log(np.clip(A, 1e-12, None)),
        "emissions": emissions,
    }


def viterbi_decode(X_seq, hmm_model):
    """Find the most likely state sequence S* = argmax P(S | O) using Viterbi DP."""
    T = len(X_seq)
    N = hmm_model["n_states"]
    log_pi = hmm_model["log_pi"]
    log_A = hmm_model["log_A"]

    # Step 1: Compute emission log-probabilities log b_j(O_t)
    log_B = compute_log_emission_probs(X_seq, hmm_model["emissions"])

    # Step 2: Initialize DP and backpointer tables
    dp = np.zeros((T, N), dtype=float)
    backpointer = np.zeros((T, N), dtype=int)

    # t = 0: initial probability + emission probability
    dp[0] = log_pi + log_B[0]

    # Step 3: Forward dynamic programming pass (O(N^2 * T))
    for t in range(1, T):
        for s in range(N):
            # Score of transitioning from every possible previous state -> s
            transition_scores = dp[t - 1] + log_A[:, s]
            best_prev = int(np.argmax(transition_scores))
            dp[t, s] = transition_scores[best_prev] + log_B[t, s]
            backpointer[t, s] = best_prev

    # Step 4: Backtrack from the highest-scoring final state at t = T - 1
    best_path = np.zeros(T, dtype=int)
    best_path[T - 1] = int(np.argmax(dp[T - 1]))
    for t in range(T - 2, -1, -1):
        best_path[t] = backpointer[t + 1, best_path[t + 1]]

    return best_path


def predict_sequences(test_X_seqs, hmm_model):
    """Run Viterbi decoding independently on each test participant's sequence."""
    predictions = []
    for X_seq in test_X_seqs:
        pred_seq = viterbi_decode(X_seq, hmm_model)
        predictions.append(pred_seq)
    return predictions


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    raw = load_har_dataset(base_dir / "data")
    data = preprocess_dataset(raw, variance_to_keep=0.95)

    n_states = len(data["activity_names"])
    model = train_hmm(data["train_X_seqs"], data["train_y_seqs"], n_states=n_states)
    preds = predict_sequences(data["test_X_seqs"], model)

    y_true_all = np.concatenate(data["test_y_seqs"])
    y_pred_all = np.concatenate(preds)
    acc = np.mean(y_true_all == y_pred_all)

    print("=== Step 3: HMM Training & Viterbi Decoding Complete ===")
    print("Initial probabilities (pi):", np.round(model["pi"], 3))
    print("Transition matrix (A) shape:", model["A"].shape)
    print(f"Quick Test Accuracy: {acc * 100:.2f}%")
