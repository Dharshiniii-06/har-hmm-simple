"""Basic unit tests verifying the from-scratch PCA, HMM, Viterbi, and metrics."""

import numpy as np

from step2_preprocess import standardize_features, group_sequences_by_subject
from step3_hmm_from_scratch import train_hmm, viterbi_decode
from step4_evaluate import compute_metrics_from_scratch


def test_standardize_and_grouping():
    X_train = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    X_test = np.array([[3.0, 4.0]])
    X_tr_s, X_te_s = standardize_features(X_train, X_test)
    assert np.allclose(np.mean(X_tr_s, axis=0), 0.0)
    assert np.allclose(X_te_s, 0.0)

    subjects = np.array([1, 1, 2, 2, 2])
    y = np.array([0, 0, 1, 1, 0])
    X = np.zeros((5, 2))
    X_seqs, y_seqs, s_ids = group_sequences_by_subject(X, y, subjects)
    assert s_ids == [1, 2]
    assert len(X_seqs[0]) == 2 and len(X_seqs[1]) == 3
    assert np.array_equal(y_seqs[1], [1, 1, 0])


def test_viterbi_and_metrics_on_synthetic_data():
    rng = np.random.default_rng(42)
    # 2 clearly separated states in 2D
    X0 = rng.normal(loc=0.0, scale=0.2, size=(30, 2))
    X1 = rng.normal(loc=5.0, scale=0.2, size=(30, 2))
    X_seq = np.vstack([X0, X1])
    y_seq = np.array([0] * 30 + [1] * 30)

    model = train_hmm([X_seq], [y_seq], n_states=2, reg_covar=1e-2)
    assert np.allclose(model["pi"].sum(), 1.0)
    assert np.allclose(model["A"].sum(axis=1), 1.0)

    pred = viterbi_decode(X_seq, model)
    assert np.array_equal(pred, y_seq)

    metrics = compute_metrics_from_scratch(y_seq, pred, ["State0", "State1"])
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0


if __name__ == "__main__":
    test_standardize_and_grouping()
    test_viterbi_and_metrics_on_synthetic_data()
    print("All unit tests passed!")
