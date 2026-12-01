"""Step 4: Compute evaluation metrics from scratch and save clear visualizations."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from step1_load_data import load_har_dataset
from step2_preprocess import preprocess_dataset
from step3_hmm_from_scratch import train_hmm, predict_sequences


def build_confusion_matrix(y_true, y_pred, n_classes):
    """Compute an (n_classes x n_classes) confusion matrix using simple Python loops."""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for actual, predicted in zip(y_true, y_pred):
        cm[actual, predicted] += 1
    return cm


def compute_metrics_from_scratch(y_true, y_pred, activity_names):
    """Compute Accuracy, Precision, Recall, F1-score, and Confusion Matrix directly."""
    n_classes = len(activity_names)
    cm = build_confusion_matrix(y_true, y_pred, n_classes)

    total_samples = len(y_true)
    accuracy = float(np.sum(y_true == y_pred) / total_samples)

    per_class = []
    for i, name in enumerate(activity_names):
        tp = cm[i, i]
        fp = int(np.sum(cm[:, i]) - tp)
        fn = int(np.sum(cm[i, :]) - tp)
        support = int(np.sum(cm[i, :]))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        per_class.append({
            "name": name,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        })

    macro_precision = float(np.mean([c["precision"] for c in per_class]))
    macro_recall = float(np.mean([c["recall"] for c in per_class]))
    macro_f1 = float(np.mean([c["f1"] for c in per_class]))

    return {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def format_report(metrics):
    """Create a readable table summarizing all classification metrics."""
    lines = [
        f"Overall Accuracy : {metrics['accuracy'] * 100:.2f}%",
        f"Macro Precision  : {metrics['macro_precision'] * 100:.2f}%",
        f"Macro Recall     : {metrics['macro_recall'] * 100:.2f}%",
        f"Macro F1-Score   : {metrics['macro_f1'] * 100:.2f}%",
        "",
        f"{'Activity':<20} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}",
        "-" * 64,
    ]
    for c in metrics["per_class"]:
        lines.append(
            f"{c['name']:<20} {c['precision']:>10.4f} {c['recall']:>10.4f} "
            f"{c['f1']:>10.4f} {c['support']:>10d}"
        )
    return "\n".join(lines)


def save_plots(cm, transition_matrix, y_true_seq, y_pred_seq, subject_id, activity_names, output_dir):
    """Save confusion matrix, transition matrix, and sample sequence decoding plots."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_classes = len(activity_names)

    # 1. Confusion Matrix Heatmap
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(n_classes),
        yticks=np.arange(n_classes),
        xticklabels=activity_names,
        yticklabels=activity_names,
        xlabel="Predicted Activity",
        ylabel="Actual Activity",
        title="HMM Confusion Matrix (Test Set)",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    thresh = cm.max() / 2.0
    for i in range(n_classes):
        for j in range(n_classes):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 2. Learned Transition Matrix (A)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(transition_matrix, cmap="Greens", vmin=0, vmax=1)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(n_classes),
        yticks=np.arange(n_classes),
        xticklabels=activity_names,
        yticklabels=activity_names,
        xlabel="Next State (S_t)",
        ylabel="Current State (S_{t-1})",
        title="Learned HMM Transition Probability Matrix (A)",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    for i in range(n_classes):
        for j in range(n_classes):
            val = transition_matrix[i, j]
            color = "white" if val > 0.5 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color)
    fig.tight_layout()
    fig.savefig(out / "transition_matrix.png", dpi=150)
    plt.close(fig)

    # 3. Actual vs Predicted Activity Timeline for 1 Test Participant
    fig, ax = plt.subplots(figsize=(10, 4))
    time_steps = np.arange(len(y_true_seq))
    ax.step(time_steps, y_true_seq, where="mid", label="Actual", linewidth=2)
    ax.step(time_steps, y_pred_seq, where="mid", label="Viterbi Predicted", linestyle="--", linewidth=1.6)
    ax.set(
        yticks=np.arange(n_classes),
        yticklabels=activity_names,
        xlabel="Window Index (2.56s windows, 50% overlap)",
        ylabel="Activity",
        title=f"Sample Viterbi Activity Sequence (Test Subject {subject_id})",
    )
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "sample_sequence_prediction.png", dpi=150)
    plt.close(fig)


def evaluate_all(test_y_seqs, pred_y_seqs, test_subjects, hmm_model, activity_names, output_dir="outputs"):
    """Compute all metrics, save report + plots, and return results."""
    y_true_all = np.concatenate(test_y_seqs)
    y_pred_all = np.concatenate(pred_y_seqs)

    metrics = compute_metrics_from_scratch(y_true_all, y_pred_all, activity_names)
    report_text = format_report(metrics)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.txt").write_text(report_text, encoding="utf-8")

    save_plots(
        cm=metrics["confusion_matrix"],
        transition_matrix=hmm_model["A"],
        y_true_seq=test_y_seqs[0],
        y_pred_seq=pred_y_seqs[0],
        subject_id=test_subjects[0],
        activity_names=activity_names,
        output_dir=out,
    )
    return metrics, report_text


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    raw = load_har_dataset(base_dir / "data")
    data = preprocess_dataset(raw, variance_to_keep=0.95)
    model = train_hmm(data["train_X_seqs"], data["train_y_seqs"], len(data["activity_names"]))
    preds = predict_sequences(data["test_X_seqs"], model)

    metrics, report = evaluate_all(
        data["test_y_seqs"],
        preds,
        data["test_subjects"],
        model,
        data["activity_names"],
        output_dir=base_dir / "outputs",
    )
    print("=== Step 4: Evaluation Complete ===")
    print(report)
