"""Run the complete HAR with Hidden Markov Model project step by step."""

from pathlib import Path
import numpy as np

from step1_load_data import load_har_dataset
from step2_preprocess import preprocess_dataset
from step3_hmm_from_scratch import train_hmm, predict_sequences
from step4_evaluate import evaluate_all


def main():
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "data"
    output_dir = base_dir / "outputs"

    print("Step 1/4: Loading UCI HAR Dataset...")
    raw_data = load_har_dataset(data_dir)
    print(f"  Train samples: {len(raw_data['X_train'])}, Test samples: {len(raw_data['X_test'])}")

    print("Step 2/4: Preprocessing (scaling, PCA, subject sequence splitting)...")
    data = preprocess_dataset(raw_data, variance_to_keep=0.95)
    print(
        f"  Features reduced: 561 -> {data['n_components']} "
        f"({data['kept_variance'] * 100:.2f}% variance retained)"
    )
    print(
        f"  Sequences: {len(data['train_X_seqs'])} train subjects, "
        f"{len(data['test_X_seqs'])} test subjects"
    )

    print("Step 3/4: Training Supervised Gaussian HMM and decoding with Viterbi...")
    n_states = len(data["activity_names"])
    hmm_model = train_hmm(
        data["train_X_seqs"],
        data["train_y_seqs"],
        n_states=n_states,
        reg_covar=1e-2,
    )
    pred_y_seqs = predict_sequences(data["test_X_seqs"], hmm_model)

    print("Step 4/4: Evaluating performance and saving plots...")
    metrics, report_text = evaluate_all(
        test_y_seqs=data["test_y_seqs"],
        pred_y_seqs=pred_y_seqs,
        test_subjects=data["test_subjects"],
        hmm_model=hmm_model,
        activity_names=data["activity_names"],
        output_dir=output_dir,
    )

    print("\n" + "=" * 64)
    print("FINAL EVALUATION RESULTS")
    print("=" * 64)
    print(report_text)
    print("\nConfusion Matrix (rows = actual, cols = predicted):")
    print(metrics["confusion_matrix"])
    print(f"\nSaved report and charts to: {output_dir}")


if __name__ == "__main__":
    main()
