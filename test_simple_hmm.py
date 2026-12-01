"""Basic unit tests verifying PCA, HMM, Viterbi, metrics, and dataset uploads."""

import io
import zipfile
import numpy as np
import pandas as pd

from step2_preprocess import standardize_features, group_sequences_by_subject, preprocess_dataset
from step3_hmm_from_scratch import train_hmm, viterbi_decode, predict_sequences
from step4_evaluate import compute_metrics_from_scratch
from dataset_upload import detect_csv_columns, load_dataset_from_csvs, load_dataset_from_zip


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


def test_csv_upload_and_pipeline():
    rng = np.random.default_rng(7)
    rows = []
    for subj in (1, 2, 3, 4):
        for act, center in [("WALKING", 0.0), ("SITTING", 4.0), ("LAYING", -4.0)]:
            for _ in range(12):
                feats = rng.normal(loc=center, scale=0.3, size=10)
                row = {f"f{i}": float(v) for i, v in enumerate(feats)}
                row["subject"] = subj
                row["activity"] = act
                rows.append(row)

    df = pd.DataFrame(rows)
    label_col, subj_col = detect_csv_columns(df)
    assert label_col == "activity"
    assert subj_col == "subject"

    raw = load_dataset_from_csvs(df, None, label_col=label_col, subject_col=subj_col)
    data = preprocess_dataset(raw, variance_to_keep=0.95, use_pca=True)
    model = train_hmm(data["train_X_seqs"], data["train_y_seqs"], len(data["activity_names"]))
    preds = predict_sequences(data["test_X_seqs"], model)
    acc = float(np.mean(np.concatenate(data["test_y_seqs"]) == np.concatenate(preds)))
    assert acc == 1.0


def test_zip_upload_and_pipeline():
    rng = np.random.default_rng(11)
    X_tr = np.vstack([rng.normal(0.0, 0.2, (20, 4)), rng.normal(5.0, 0.2, (20, 4))])
    y_tr = np.array([1] * 20 + [2] * 20)
    X_te = np.vstack([rng.normal(0.0, 0.2, (10, 4)), rng.normal(5.0, 0.2, (10, 4))])
    y_te = np.array([1] * 10 + [2] * 10)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        s_tr = io.StringIO()
        np.savetxt(s_tr, X_tr)
        zf.writestr("UCI HAR Dataset/train/X_train.txt", s_tr.getvalue())

        s_ytr = io.StringIO()
        np.savetxt(s_ytr, y_tr, fmt="%d")
        zf.writestr("UCI HAR Dataset/train/y_train.txt", s_ytr.getvalue())

        s_te = io.StringIO()
        np.savetxt(s_te, X_te)
        zf.writestr("UCI HAR Dataset/test/X_test.txt", s_te.getvalue())

        s_yte = io.StringIO()
        np.savetxt(s_yte, y_te, fmt="%d")
        zf.writestr("UCI HAR Dataset/test/y_test.txt", s_yte.getvalue())

        zf.writestr("UCI HAR Dataset/activity_labels.txt", "1 WALKING\n2 LAYING\n")

    raw = load_dataset_from_zip(buf.getvalue())
    assert raw["activity_names"] == ["Walking", "Laying"]
    data = preprocess_dataset(raw, use_pca=False)
    model = train_hmm(data["train_X_seqs"], data["train_y_seqs"], 2)
    preds = predict_sequences(data["test_X_seqs"], model)
    acc = float(np.mean(np.concatenate(data["test_y_seqs"]) == np.concatenate(preds)))
    assert acc == 1.0


if __name__ == "__main__":
    test_standardize_and_grouping()
    test_viterbi_and_metrics_on_synthetic_data()
    test_csv_upload_and_pipeline()
    test_zip_upload_and_pipeline()
    print("All unit tests passed!")
