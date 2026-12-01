"""Streamlit web interface for Human Activity Recognition using Hidden Markov Model."""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

from step1_load_data import load_har_dataset
from step2_preprocess import preprocess_dataset
from step3_hmm_from_scratch import train_hmm, predict_sequences
from step4_evaluate import compute_metrics_from_scratch


st.set_page_config(
    page_title="HAR using Hidden Markov Model",
    page_icon="🏃",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading UCI HAR dataset...")
def get_raw_data():
    base_dir = Path(__file__).resolve().parent
    return load_har_dataset(base_dir / "data")


@st.cache_resource(show_spinner="Preprocessing, training HMM, and running Viterbi...")
def run_hmm_pipeline(pca_variance, reg_covar):
    raw_data = get_raw_data()
    data = preprocess_dataset(raw_data, variance_to_keep=pca_variance)

    n_states = len(data["activity_names"])
    model = train_hmm(
        data["train_X_seqs"],
        data["train_y_seqs"],
        n_states=n_states,
        reg_covar=reg_covar,
    )
    pred_y_seqs = predict_sequences(data["test_X_seqs"], model)

    y_true_all = np.concatenate(data["test_y_seqs"])
    y_pred_all = np.concatenate(pred_y_seqs)
    metrics = compute_metrics_from_scratch(y_true_all, y_pred_all, data["activity_names"])

    return data, model, pred_y_seqs, metrics


def plot_confusion_matrix(cm, activity_names):
    n_classes = len(activity_names)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(n_classes),
        yticks=np.arange(n_classes),
        xticklabels=activity_names,
        yticklabels=activity_names,
        xlabel="Predicted Activity",
        ylabel="Actual Activity",
        title="Confusion Matrix (Test Set)",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    thresh = cm.max() / 2.0
    for i in range(n_classes):
        for j in range(n_classes):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color)
    fig.tight_layout()
    return fig


def plot_transition_matrix(transition_matrix, activity_names):
    n_classes = len(activity_names)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(transition_matrix, cmap="Greens", vmin=0, vmax=1)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(n_classes),
        yticks=np.arange(n_classes),
        xticklabels=activity_names,
        yticklabels=activity_names,
        xlabel="Next State (S_t)",
        ylabel="Current State (S_{t-1})",
        title="Learned Transition Matrix (A)",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    for i in range(n_classes):
        for j in range(n_classes):
            val = transition_matrix[i, j]
            color = "white" if val > 0.5 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color)
    fig.tight_layout()
    return fig


def plot_sequence_timeline(y_true_seq, y_pred_seq, subject_id, activity_names):
    n_classes = len(activity_names)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    time_steps = np.arange(len(y_true_seq))
    ax.step(time_steps, y_true_seq, where="mid", label="Actual", linewidth=2)
    ax.step(
        time_steps,
        y_pred_seq,
        where="mid",
        label="Viterbi Predicted",
        linestyle="--",
        linewidth=1.6,
    )
    ax.set(
        yticks=np.arange(n_classes),
        yticklabels=activity_names,
        xlabel="Window Index (2.56s windows, 50% overlap)",
        ylabel="Activity",
        title=f"Viterbi Decoded Activity Sequence — Test Subject {subject_id}",
    )
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def main():
    st.title("Human Activity Recognition Using Hidden Markov Model (HMM)")
    st.caption(
        "Built from scratch in simple Python & NumPy on the UCI Smartphone Sensor Dataset"
    )

    with st.sidebar:
        st.header("Model Settings")
        pca_variance = st.slider(
            "PCA Variance Retained",
            min_value=0.80,
            max_value=0.99,
            value=0.95,
            step=0.01,
        )
        reg_covar = st.select_slider(
            "Covariance Regularization",
            options=[1e-3, 1e-2, 5e-2, 1e-1],
            value=1e-2,
        )

    data, model, pred_y_seqs, metrics = run_hmm_pipeline(pca_variance, reg_covar)
    activity_names = data["activity_names"]

    # Top KPI cards
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
    c2.metric("Macro Precision", f"{metrics['macro_precision'] * 100:.2f}%")
    c3.metric("Macro Recall", f"{metrics['macro_recall'] * 100:.2f}%")
    c4.metric("Macro F1-Score", f"{metrics['macro_f1'] * 100:.2f}%")
    c5.metric("PCA Features", f"{data['n_components']} / 561")

    st.divider()

    # Per-class metrics table
    st.subheader("Per-Activity Classification Metrics")
    table_rows = [
        {
            "Activity": row["name"],
            "Precision": f"{row['precision']:.4f}",
            "Recall": f"{row['recall']:.4f}",
            "F1-Score": f"{row['f1']:.4f}",
            "Support": row["support"],
        }
        for row in metrics["per_class"]
    ]
    st.dataframe(table_rows, use_container_width=True, hide_index=True)

    # Confusion Matrix & Transition Matrix side-by-side
    col_left, col_right = st.columns(2)
    with col_left:
        fig_cm = plot_confusion_matrix(metrics["confusion_matrix"], activity_names)
        st.pyplot(fig_cm)
        plt.close(fig_cm)
    with col_right:
        fig_tm = plot_transition_matrix(model["A"], activity_names)
        st.pyplot(fig_tm)
        plt.close(fig_tm)

    st.divider()

    # Interactive test subject sequence explorer
    st.subheader("Viterbi Sequence Prediction Explorer")
    test_subjects = data["test_subjects"]
    selected_idx = st.selectbox(
        "Select Test Participant (Subject ID)",
        options=list(range(len(test_subjects))),
        format_func=lambda idx: f"Subject {test_subjects[idx]} ({len(data['test_y_seqs'][idx])} windows)",
    )

    y_true_seq = data["test_y_seqs"][selected_idx]
    y_pred_seq = pred_y_seqs[selected_idx]
    subj_acc = np.mean(y_true_seq == y_pred_seq) * 100
    st.write(f"**Subject {test_subjects[selected_idx]} Sequence Accuracy:** {subj_acc:.2f}%")

    fig_seq = plot_sequence_timeline(
        y_true_seq, y_pred_seq, test_subjects[selected_idx], activity_names
    )
    st.pyplot(fig_seq)
    plt.close(fig_seq)

    with st.expander("How the HMM Parameters (pi, A, B) & Viterbi Work"):
        st.markdown(
            """
            - **Hidden States ($S_t$):** 6 activities (`Walking`, `Walking Upstairs`, `Walking Downstairs`, `Sitting`, `Standing`, `Laying`).
            - **Initial Probabilities ($\\pi$):** Estimated from the starting activity of each training participant.
            - **Transition Matrix ($A$):** $A_{ij} = P(S_t = j \\mid S_{t-1} = i)$, computed strictly within participant boundaries.
            - **Emission Model ($B$):** Multivariate Gaussian distribution per activity in PCA space.
            - **Viterbi Algorithm:** Uses dynamic programming in log-space to decode the most likely sequence of activities for each test participant.
            """
        )


if __name__ == "__main__":
    main()
