"""Sleek Streamlit web app for Human Activity Recognition using Hidden Markov Model."""

import base64
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

from step1_load_data import load_har_dataset
from step2_preprocess import preprocess_dataset
from step3_hmm_from_scratch import train_hmm, predict_sequences
from step4_evaluate import compute_metrics_from_scratch, format_report
from dataset_upload import (
    load_dataset_from_zip,
    detect_csv_columns,
    load_dataset_from_csvs,
)


BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets" / "activities"

ACTIVITY_IMAGE_FILES = {
    "walking": "walking.jpg",
    "walking upstairs": "walking_upstairs.jpg",
    "walking downstairs": "walking_downstairs.jpg",
    "sitting": "sitting.jpg",
    "standing": "standing.jpg",
    "laying": "laying.jpg",
}

ACTIVITY_COLORS = {
    "walking": "#3B82F6",
    "walking upstairs": "#10B981",
    "walking downstairs": "#F59E0B",
    "sitting": "#8B5CF6",
    "standing": "#06B6D4",
    "laying": "#F43F5E",
}


st.set_page_config(
    page_title="HAR · Hidden Markov Model",
    page_icon="🏃",
    layout="wide",
    initial_sidebar_state="expanded",
)


def get_theme_palette(is_dark):
    """Return consistent color tokens for CSS and Matplotlib charts."""
    if is_dark:
        return {
            "bg": "#0B1120",
            "sidebar_bg": "#111827",
            "card_bg": "#162033",
            "card_border": "#263449",
            "text": "#F1F5F9",
            "muted": "#94A3B8",
            "accent": "#38BDF8",
            "accent_soft": "rgba(56, 189, 248, 0.14)",
            "plot_bg": "#162033",
            "grid": "#293548",
            "actual_line": "#38BDF8",
            "pred_line": "#F59E0B",
        }
    return {
        "bg": "#F8FAFC",
        "sidebar_bg": "#FFFFFF",
        "card_bg": "#FFFFFF",
        "card_border": "#E2E8F0",
        "text": "#0F172A",
        "muted": "#64748B",
        "accent": "#2563EB",
        "accent_soft": "rgba(37, 99, 235, 0.10)",
        "plot_bg": "#FFFFFF",
        "grid": "#E2E8F0",
        "actual_line": "#2563EB",
        "pred_line": "#EA580C",
    }


def apply_theme_css(palette, is_dark):
    """Inject clean, modern CSS styling matching the selected Light or Dark theme."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {palette['bg']};
            color: {palette['text']};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {palette['sidebar_bg']};
            border-right: 1px solid {palette['card_border']};
        }}
        section[data-testid="stSidebar"] * {{
            color: {palette['text']};
        }}
        h1, h2, h3, h4, p, span, label, div {{
            color: {palette['text']};
        }}
        .hero-box {{
            background: {palette['card_bg']};
            border: 1px solid {palette['card_border']};
            border-radius: 16px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1rem;
        }}
        .hero-title {{
            font-size: 1.75rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
            color: {palette['text']};
        }}
        .hero-sub {{
            font-size: 0.95rem;
            color: {palette['muted']};
            margin: 0;
        }}
        .status-pill {{
            display: inline-block;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            font-size: 0.80rem;
            font-weight: 600;
            background: {palette['accent_soft']};
            color: {palette['accent']};
            border: 1px solid {palette['accent']};
            margin-top: 0.6rem;
        }}
        .kpi-card {{
            background: {palette['card_bg']};
            border: 1px solid {palette['card_border']};
            border-radius: 14px;
            padding: 0.95rem 1.1rem;
            text-align: left;
        }}
        .kpi-label {{
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {palette['muted']};
            margin-bottom: 0.25rem;
        }}
        .kpi-value {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {palette['text']};
            line-height: 1.2;
        }}
        .activity-card {{
            background: {palette['card_bg']};
            border: 1px solid {palette['card_border']};
            border-radius: 14px;
            padding: 0.85rem 1rem;
            display: flex;
            align-items: center;
            gap: 0.9rem;
            margin-bottom: 0.75rem;
        }}
        .activity-thumb {{
            width: 72px;
            height: 72px;
            border-radius: 12px;
            object-fit: cover;
            border: 1px solid {palette['card_border']};
            background: #F8FAFC;
            flex-shrink: 0;
        }}
        .activity-fallback {{
            width: 72px;
            height: 72px;
            border-radius: 12px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.5rem;
            font-weight: 700;
            background: {palette['accent_soft']};
            color: {palette['accent']};
            border: 1px solid {palette['card_border']};
            flex-shrink: 0;
        }}
        .activity-name {{
            font-size: 1.0rem;
            font-weight: 700;
            color: {palette['text']};
            margin-bottom: 0.2rem;
        }}
        .activity-stats {{
            font-size: 0.82rem;
            color: {palette['muted']};
            line-height: 1.45;
        }}
        .f1-badge {{
            display: inline-block;
            padding: 0.12rem 0.5rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            margin-bottom: 0.25rem;
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 0.5rem;
            border-bottom: 1px solid {palette['card_border']};
        }}
        .stTabs [data-baseweb="tab"] {{
            background: {palette['card_bg']};
            border: 1px solid {palette['card_border']};
            border-radius: 10px 10px 0 0;
            padding: 0.55rem 1rem;
            color: {palette['muted']};
        }}
        .stTabs [aria-selected="true"] {{
            border-bottom: 2px solid {palette['accent']} !important;
            color: {palette['text']} !important;
            font-weight: 600;
        }}
        div[data-testid="stExpander"] {{
            background: {palette['card_bg']};
            border: 1px solid {palette['card_border']};
            border-radius: 12px;
        }}
        .stButton > button, .stDownloadButton > button {{
            background: {palette['card_bg']};
            color: {palette['text']};
            border: 1px solid {palette['card_border']};
            border-radius: 10px;
        }}
        .stSelectbox div[data-baseweb="select"] > div {{
            background-color: {palette['card_bg']};
            border-color: {palette['card_border']};
            color: {palette['text']};
        }}
        header[data-testid="stHeader"] {{
            background: {'rgba(11, 17, 32, 0.85)' if is_dark else 'rgba(248, 250, 252, 0.85)'};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def get_activity_image_b64(activity_name):
    """Return a base64 data URI for the activity's illustration if available."""
    key = activity_name.strip().lower().replace("_", " ")
    filename = ACTIVITY_IMAGE_FILES.get(key)
    if not filename:
        return None
    img_path = ASSETS_DIR / filename
    if not img_path.exists():
        return None
    encoded = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


@st.cache_data(show_spinner=False)
def build_sample_csv_bytes():
    """Create a small realistic 6-activity sequential CSV sample users can test-upload."""
    rng = np.random.default_rng(7)
    rows = []
    activities = [
        ("WALKING", 0.8),
        ("WALKING_UPSTAIRS", 1.8),
        ("WALKING_DOWNSTAIRS", -1.2),
        ("SITTING", -0.2),
        ("STANDING", 0.1),
        ("LAYING", -2.5),
    ]
    for subj in (1, 2, 3, 4):
        for act_name, center in activities:
            for _ in range(15):
                feats = rng.normal(loc=center, scale=0.35, size=12)
                row = {f"sensor_{i+1}": round(float(v), 5) for i, v in enumerate(feats)}
                row["subject"] = subj
                row["activity"] = act_name
                rows.append(row)
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


@st.cache_resource(show_spinner="Loading default UCI HAR dataset...")
def get_default_uci_data():
    return load_har_dataset(BASE_DIR / "data")


@st.cache_data(show_spinner="Training HMM & decoding sequences with Viterbi...")
def run_pipeline_cached(
    source_tag,
    _raw_data,
    pca_variance,
    use_pca,
    reg_covar,
    smoothing,
):
    """Preprocess data, train Gaussian HMM, run Viterbi, and compute all metrics."""
    # source_tag ensures Streamlit cache separates default vs uploaded datasets cleanly
    _ = source_tag
    data = preprocess_dataset(_raw_data, variance_to_keep=pca_variance, use_pca=use_pca)
    n_states = len(data["activity_names"])

    model = train_hmm(
        data["train_X_seqs"],
        data["train_y_seqs"],
        n_states=n_states,
        reg_covar=reg_covar,
        smoothing=smoothing,
    )
    pred_y_seqs = predict_sequences(data["test_X_seqs"], model)

    y_true_all = np.concatenate(data["test_y_seqs"])
    y_pred_all = np.concatenate(pred_y_seqs)
    metrics = compute_metrics_from_scratch(y_true_all, y_pred_all, data["activity_names"])
    report_text = format_report(metrics)

    return data, model, pred_y_seqs, metrics, report_text


def style_matplotlib_axes(fig, ax, palette):
    """Apply Light/Dark colors cleanly to any Matplotlib figure and axis."""
    fig.patch.set_facecolor(palette["plot_bg"])
    ax.set_facecolor(palette["plot_bg"])
    ax.title.set_color(palette["text"])
    ax.xaxis.label.set_color(palette["text"])
    ax.yaxis.label.set_color(palette["text"])
    ax.tick_params(colors=palette["muted"])
    for spine in ax.spines.values():
        spine.set_edgecolor(palette["card_border"])


def plot_confusion_matrix(cm, activity_names, palette, is_dark):
    n_classes = len(activity_names)
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    cmap = "YlGnBu" if is_dark else "Blues"
    im = ax.imshow(cm, cmap=cmap)
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors=palette["muted"])

    ax.set(
        xticks=np.arange(n_classes),
        yticks=np.arange(n_classes),
        xticklabels=activity_names,
        yticklabels=activity_names,
        xlabel="Predicted Activity",
        ylabel="Actual Activity",
        title="Confusion Matrix (Test Set)",
    )
    plt.setp(ax.get_xticklabels(), rotation=28, ha="right", fontsize=9)
    plt.setp(ax.get_yticklabels(), fontsize=9)

    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(n_classes):
        for j in range(n_classes):
            val = cm[i, j]
            if is_dark:
                color = "#0F172A" if val > thresh else "#F1F5F9"
            else:
                color = "#FFFFFF" if val > thresh else "#0F172A"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=9, fontweight="bold")

    style_matplotlib_axes(fig, ax, palette)
    fig.tight_layout()
    return fig


def plot_transition_matrix(transition_matrix, activity_names, palette, is_dark):
    n_classes = len(activity_names)
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    cmap = "viridis" if is_dark else "Greens"
    im = ax.imshow(transition_matrix, cmap=cmap, vmin=0, vmax=1)
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors=palette["muted"])

    ax.set(
        xticks=np.arange(n_classes),
        yticks=np.arange(n_classes),
        xticklabels=activity_names,
        yticklabels=activity_names,
        xlabel="Next State (S_t)",
        ylabel="Current State (S_{t-1})",
        title="Learned Transition Matrix (A)",
    )
    plt.setp(ax.get_xticklabels(), rotation=28, ha="right", fontsize=9)
    plt.setp(ax.get_yticklabels(), fontsize=9)

    for i in range(n_classes):
        for j in range(n_classes):
            val = transition_matrix[i, j]
            if is_dark:
                color = "#0F172A" if val > 0.55 else "#F1F5F9"
            else:
                color = "#FFFFFF" if val > 0.50 else "#0F172A"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=8.5)

    style_matplotlib_axes(fig, ax, palette)
    fig.tight_layout()
    return fig


def plot_initial_probabilities(pi, activity_names, palette):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    colors = [
        ACTIVITY_COLORS.get(name.strip().lower(), palette["accent"])
        for name in activity_names
    ]
    bars = ax.bar(activity_names, pi, color=colors, width=0.55)
    ax.set(
        ylabel="Probability π",
        title="Initial State Distribution (π)",
        ylim=(0, max(float(np.max(pi)) * 1.24, 0.2)),
    )
    plt.setp(ax.get_xticklabels(), rotation=22, ha="right", fontsize=8.5)
    ax.grid(axis="y", color=palette["grid"], linestyle="--", alpha=0.6)
    for bar, val in zip(bars, pi):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.01,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            color=palette["text"],
            fontsize=8.5,
            fontweight="bold",
        )
    style_matplotlib_axes(fig, ax, palette)
    fig.tight_layout()
    return fig


def plot_actual_vs_predicted_counts(cm, activity_names, palette):
    actual_counts = np.sum(cm, axis=1)
    pred_counts = np.sum(cm, axis=0)
    x = np.arange(len(activity_names))
    width = 0.36

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.bar(x - width / 2, actual_counts, width, label="Actual", color=palette["actual_line"])
    ax.bar(x + width / 2, pred_counts, width, label="Predicted", color=palette["pred_line"])
    ax.set(
        xticks=x,
        xticklabels=activity_names,
        ylabel="Window Count",
        title="Actual vs. Predicted Counts (Test Set)",
    )
    plt.setp(ax.get_xticklabels(), rotation=22, ha="right", fontsize=8.5)
    ax.grid(axis="y", color=palette["grid"], linestyle="--", alpha=0.6)
    legend = ax.legend(frameon=True)
    legend.get_frame().set_facecolor(palette["card_bg"])
    legend.get_frame().set_edgecolor(palette["card_border"])
    for text in legend.get_texts():
        text.set_color(palette["text"])
    style_matplotlib_axes(fig, ax, palette)
    fig.tight_layout()
    return fig


def plot_sequence_timeline(y_true_seq, y_pred_seq, subject_id, activity_names, palette):
    n_classes = len(activity_names)
    fig, ax = plt.subplots(figsize=(11.5, 4.0))
    time_steps = np.arange(len(y_true_seq))

    ax.step(
        time_steps,
        y_true_seq,
        where="mid",
        label="Actual Activity",
        color=palette["actual_line"],
        linewidth=2.3,
    )
    ax.step(
        time_steps,
        y_pred_seq,
        where="mid",
        label="Viterbi Predicted",
        color=palette["pred_line"],
        linestyle="--",
        linewidth=1.8,
    )
    ax.set(
        yticks=np.arange(n_classes),
        yticklabels=activity_names,
        xlabel="Window Index (Chronological Sequence)",
        ylabel="Activity State",
        title=f"Viterbi Sequence Decoding — Subject {subject_id}",
    )
    legend = ax.legend(loc="lower right", frameon=True)
    legend.get_frame().set_facecolor(palette["card_bg"])
    legend.get_frame().set_edgecolor(palette["card_border"])
    for text in legend.get_texts():
        text.set_color(palette["text"])

    ax.grid(color=palette["grid"], alpha=0.6)
    style_matplotlib_axes(fig, ax, palette)
    fig.tight_layout()
    return fig


def render_activity_card(row, palette):
    """Render a sleek activity metric card featuring the activity's illustration."""
    name = row["name"]
    accent = ACTIVITY_COLORS.get(name.strip().lower(), palette["accent"])
    img_b64 = get_activity_image_b64(name)
    if img_b64:
        thumb_html = f'<img src="{img_b64}" class="activity-thumb" alt="{name}" />'
    else:
        initials = "".join(word[0].upper() for word in name.split()[:2]) or "A"
        thumb_html = f'<div class="activity-fallback">{initials}</div>'

    st.markdown(
        f"""
        <div class="activity-card">
            {thumb_html}
            <div>
                <div class="activity-name">{name}</div>
                <span class="f1-badge" style="background: {accent}22; color: {accent}; border: 1px solid {accent}55;">
                    F1: {row['f1'] * 100:.1f}%
                </span>
                <div class="activity-stats">
                    Precision: <b>{row['precision'] * 100:.1f}%</b> &nbsp;·&nbsp;
                    Recall: <b>{row['recall'] * 100:.1f}%</b><br/>
                    Test Windows: <b>{row['support']}</b>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pose_box(title, activity_name, palette):
    """Show the predicted or actual activity image for a selected time window."""
    img_b64 = get_activity_image_b64(activity_name)
    accent = ACTIVITY_COLORS.get(activity_name.strip().lower(), palette["accent"])
    if img_b64:
        thumb_html = f'<img src="{img_b64}" class="activity-thumb" alt="{activity_name}" />'
    else:
        initials = "".join(word[0].upper() for word in activity_name.split()[:2]) or "A"
        thumb_html = f'<div class="activity-fallback">{initials}</div>'

    st.markdown(
        f"""
        <div class="activity-card">
            {thumb_html}
            <div>
                <div class="kpi-label" style="margin-bottom: 0.15rem;">{title}</div>
                <div class="activity-name" style="color: {accent}; font-size: 1.15rem;">{activity_name}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    if "dark_mode" not in st.session_state:
        st.session_state["dark_mode"] = True

    # Sidebar controls
    with st.sidebar:
        st.header("Appearance")
        is_dark = st.toggle("Dark Theme", key="dark_mode")

        st.divider()
        st.header("Dataset Source")
        dataset_mode = st.radio(
            "Choose Dataset",
            options=["Default (UCI HAR)", "Upload Custom Dataset"],
            index=0,
        )

        raw_data = None
        source_label = "Default UCI HAR Dataset"
        source_tag = "default_uci_har"
        upload_notice = None

        if dataset_mode == "Upload Custom Dataset":
            upload_kind = st.radio(
                "Upload Format",
                options=["CSV File(s)", "UCI-Format ZIP"],
                horizontal=True,
            )

            if upload_kind == "UCI-Format ZIP":
                zip_file = st.file_uploader(
                    "Upload .zip with X_train.txt, y_train.txt, X_test.txt, y_test.txt",
                    type=["zip"],
                )
                if zip_file is not None:
                    try:
                        zip_bytes = zip_file.getvalue()
                        raw_data = load_dataset_from_zip(zip_bytes)
                        source_label = f"Uploaded ZIP · {zip_file.name}"
                        source_tag = f"zip_{zip_file.name}_{len(zip_bytes)}"
                    except Exception as exc:
                        upload_notice = f"ZIP error: {exc} — showing Default UCI HAR Dataset instead."
                else:
                    upload_notice = "No ZIP uploaded yet — using Default UCI HAR Dataset."
            else:
                train_csv = st.file_uploader(
                    "Upload Training CSV (or single combined CSV)",
                    type=["csv"],
                )
                test_csv = st.file_uploader(
                    "Upload Testing CSV (optional — auto-splits 70/30 if omitted)",
                    type=["csv"],
                )

                if train_csv is not None:
                    try:
                        train_df = pd.read_csv(train_csv)
                        test_df = pd.read_csv(test_csv) if test_csv is not None else None
                        guess_label, guess_subj = detect_csv_columns(train_df)

                        cols = list(train_df.columns)
                        label_col = st.selectbox(
                            "Activity / Label Column",
                            options=cols,
                            index=cols.index(guess_label),
                        )
                        subj_options = ["(None — single continuous sequence)"] + [
                            c for c in cols if c != label_col
                        ]
                        subj_default_idx = (
                            subj_options.index(guess_subj) if guess_subj in subj_options else 0
                        )
                        subj_choice = st.selectbox(
                            "Subject / Sequence ID Column (optional)",
                            options=subj_options,
                            index=subj_default_idx,
                        )
                        subject_col = None if subj_choice.startswith("(None") else subj_choice

                        raw_data = load_dataset_from_csvs(
                            train_df, test_df, label_col=label_col, subject_col=subject_col
                        )
                        test_name = f" + {test_csv.name}" if test_csv is not None else " (70/30 split)"
                        source_label = f"Uploaded CSV · {train_csv.name}{test_name}"
                        source_tag = (
                            f"csv_{train_csv.name}_{len(train_df)}_{label_col}_{subject_col}_"
                            f"{len(test_df) if test_df is not None else 0}"
                        )
                    except Exception as exc:
                        upload_notice = f"CSV error: {exc} — showing Default UCI HAR Dataset instead."
                else:
                    upload_notice = "No CSV uploaded yet — using Default UCI HAR Dataset."

            st.download_button(
                label="Download Sample CSV Template",
                data=build_sample_csv_bytes(),
                file_name="sample_har_dataset.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.divider()
        st.header("HMM & Preprocessing")
        use_pca = st.toggle("Use PCA Dimensionality Reduction", value=True)
        pca_variance = st.slider(
            "PCA Variance Retained",
            min_value=0.80,
            max_value=0.99,
            value=0.95,
            step=0.01,
            disabled=not use_pca,
        )
        reg_covar = st.select_slider(
            "Covariance Regularization",
            options=[1e-3, 1e-2, 5e-2, 1e-1],
            value=1e-2,
        )
        smoothing = st.slider(
            "Transition & Initial Smoothing (α)",
            min_value=0.1,
            max_value=10.0,
            value=1.0,
            step=0.1,
            help="Laplace smoothing α applied to initial (π) and transition (A) counts.",
        )

    palette = get_theme_palette(is_dark)
    apply_theme_css(palette, is_dark)

    if raw_data is None:
        raw_data = get_default_uci_data()

    # Hero Header
    st.markdown(
        f"""
        <div class="hero-box">
            <div class="hero-title">Human Activity Recognition · Hidden Markov Model</div>
            <p class="hero-sub">
                Supervised Gaussian HMM &amp; Viterbi sequence decoder built from scratch in simple Python &amp; NumPy.
            </p>
            <span class="status-pill">{source_label}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if upload_notice:
        st.info(upload_notice)

    # Run pipeline
    try:
        data, model, pred_y_seqs, metrics, report_text = run_pipeline_cached(
            source_tag=source_tag,
            _raw_data=raw_data,
            pca_variance=pca_variance,
            use_pca=use_pca,
            reg_covar=reg_covar,
            smoothing=smoothing,
        )
    except Exception as exc:
        st.error(f"Could not train HMM on the uploaded dataset: {exc}")
        st.stop()

    activity_names = data["activity_names"]
    n_orig_features = len(raw_data.get("feature_names", [])) or int(
        np.asarray(raw_data["X_train"]).shape[1]
    )
    n_train_windows = sum(len(s) for s in data["train_X_seqs"])
    n_test_windows = sum(len(s) for s in data["test_X_seqs"])

    # Track previous run so KPI cards show live deltas when sliders change
    curr_sig = (source_tag, use_pca, pca_variance, reg_covar, smoothing)
    prev = st.session_state.get("prev_hmm_summary")
    if prev is not None and prev["sig"] != curr_sig:
        st.session_state["last_delta"] = {
            "acc": (metrics["accuracy"] - prev["acc"]) * 100,
            "prec": (metrics["macro_precision"] - prev["prec"]) * 100,
            "rec": (metrics["macro_recall"] - prev["rec"]) * 100,
            "f1": (metrics["macro_f1"] - prev["f1"]) * 100,
            "dims": data["n_components"] - prev["dims"],
        }
    st.session_state["prev_hmm_summary"] = {
        "sig": curr_sig,
        "acc": metrics["accuracy"],
        "prec": metrics["macro_precision"],
        "rec": metrics["macro_recall"],
        "f1": metrics["macro_f1"],
        "dims": data["n_components"],
    }
    deltas = st.session_state.get("last_delta", {})

    def _fmt_delta(val, suffix="%"):
        if val is None or abs(val) < 1e-6:
            return f"<span style='color:{palette['muted']}; font-size:0.76rem;'>no change</span>"
        color = "#10B981" if val > 0 else "#F43F5E"
        sign = "+" if val > 0 else ""
        return f"<span style='color:{color}; font-size:0.76rem; font-weight:600;'>{sign}{val:.2f}{suffix} vs prev</span>"

    def _fmt_dim_delta(val):
        if val is None or val == 0:
            return f"<span style='color:{palette['muted']}; font-size:0.76rem;'>no change</span>"
        sign = "+" if val > 0 else ""
        return f"<span style='color:{palette['accent']}; font-size:0.76rem; font-weight:600;'>{sign}{val} dims vs prev</span>"

    # Top KPI cards
    k1, k2, k3, k4, k5 = st.columns(5)
    kpis = [
        (k1, "Overall Accuracy", f"{metrics['accuracy'] * 100:.2f}%", _fmt_delta(deltas.get("acc"))),
        (k2, "Macro Precision", f"{metrics['macro_precision'] * 100:.2f}%", _fmt_delta(deltas.get("prec"))),
        (k3, "Macro Recall", f"{metrics['macro_recall'] * 100:.2f}%", _fmt_delta(deltas.get("rec"))),
        (k4, "Macro F1-Score", f"{metrics['macro_f1'] * 100:.2f}%", _fmt_delta(deltas.get("f1"))),
        (k5, "Features (PCA / Raw)", f"{data['n_components']} / {n_orig_features}", _fmt_dim_delta(deltas.get("dims"))),
    ]
    for col, label, value, delta_html in kpis:
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{value}</div>
                    <div style="margin-top:0.25rem;">{delta_html}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.caption(
        f"Train: **{n_train_windows:,}** windows across **{len(data['train_subjects'])}** sequence(s) · "
        f"Test: **{n_test_windows:,}** windows across **{len(data['test_subjects'])}** sequence(s) · "
        f"Explained Variance: **{data['kept_variance'] * 100:.2f}%** · "
        f"Smoothing α: **{smoothing:.1f}**"
    )

    # Activity cards with precise illustrations
    st.subheader("Recognized Activities")
    per_class = metrics["per_class"]
    for i in range(0, len(per_class), 3):
        cols = st.columns(3)
        for j, col in enumerate(cols):
            if i + j < len(per_class):
                with col:
                    render_activity_card(per_class[i + j], palette)

    # Organized visualization tabs
    tab_matrices, tab_viterbi, tab_report = st.tabs(
        ["Confusion & Transition Matrices", "Viterbi Sequence Explorer", "Classification Report & Math"]
    )

    with tab_matrices:
        st.caption(
            "Confusion Matrix & Predicted Counts respond to PCA, Covariance Regularization, and Smoothing α. "
            "Transition Matrix (A) and Initial Distribution (π) depend on sequence labels and Smoothing α."
        )
        col_left, col_right = st.columns(2)
        with col_left:
            fig_cm = plot_confusion_matrix(
                metrics["confusion_matrix"], activity_names, palette, is_dark
            )
            st.pyplot(fig_cm, use_container_width=True)
            plt.close(fig_cm)
        with col_right:
            fig_tm = plot_transition_matrix(model["A"], activity_names, palette, is_dark)
            st.pyplot(fig_tm, use_container_width=True)
            plt.close(fig_tm)

        c_bot1, c_bot2 = st.columns(2)
        with c_bot1:
            fig_counts = plot_actual_vs_predicted_counts(
                metrics["confusion_matrix"], activity_names, palette
            )
            st.pyplot(fig_counts, use_container_width=True)
            plt.close(fig_counts)
        with c_bot2:
            fig_pi = plot_initial_probabilities(model["pi"], activity_names, palette)
            st.pyplot(fig_pi, use_container_width=True)
            plt.close(fig_pi)

    with tab_viterbi:
        test_subjects = data["test_subjects"]
        selected_idx = st.selectbox(
            "Select Test Subject / Sequence",
            options=list(range(len(test_subjects))),
            format_func=lambda idx: f"Subject {test_subjects[idx]} ({len(data['test_y_seqs'][idx])} windows)",
        )

        y_true_seq = data["test_y_seqs"][selected_idx]
        y_pred_seq = pred_y_seqs[selected_idx]
        subj_acc = float(np.mean(y_true_seq == y_pred_seq) * 100)

        st.markdown(
            f"**Subject {test_subjects[selected_idx]} Accuracy:** `{subj_acc:.2f}%` "
            f"({int(np.sum(y_true_seq == y_pred_seq))}/{len(y_true_seq)} windows matched)"
        )

        fig_seq = plot_sequence_timeline(
            y_true_seq, y_pred_seq, test_subjects[selected_idx], activity_names, palette
        )
        st.pyplot(fig_seq, use_container_width=True)
        plt.close(fig_seq)

        # Interactive window-level inspector with precise activity images
        if len(y_true_seq) > 1:
            win_idx = st.slider(
                "Inspect Time Window (Actual vs. Viterbi Prediction)",
                min_value=0,
                max_value=len(y_true_seq) - 1,
                value=0,
            )
        else:
            win_idx = 0

        actual_name = activity_names[int(y_true_seq[win_idx])]
        pred_name = activity_names[int(y_pred_seq[win_idx])]
        w1, w2 = st.columns(2)
        with w1:
            render_pose_box(f"Window #{win_idx} · Actual Activity", actual_name, palette)
        with w2:
            match_tag = "Match" if actual_name == pred_name else "Mismatch"
            render_pose_box(
                f"Window #{win_idx} · Viterbi Predicted ({match_tag})",
                pred_name,
                palette,
            )

    with tab_report:
        table_rows = [
            {
                "Activity": row["name"],
                "Precision": f"{row['precision']:.4f}",
                "Recall": f"{row['recall']:.4f}",
                "F1-Score": f"{row['f1']:.4f}",
                "Support": row["support"],
            }
            for row in per_class
        ]
        st.dataframe(table_rows, use_container_width=True, hide_index=True)

        st.download_button(
            label="Download Classification Report (.txt)",
            data=report_text.encode("utf-8"),
            file_name="har_hmm_report.txt",
            mime="text/plain",
        )

        with st.expander("How the HMM Parameters (π, A, B) & Viterbi Algorithm Work"):
            st.markdown(
                """
                - **Hidden States ($S_t$):** Activity classes (e.g., Walking, Walking Upstairs, Walking Downstairs, Sitting, Standing, Laying).
                - **Initial Probabilities ($\\pi$):** Probability that a participant's sequence starts in activity $i$, estimated with Laplace smoothing.
                - **Transition Matrix ($A$):** $A_{ij} = P(S_t = j \\mid S_{t-1} = i)$, estimated strictly within each participant's temporal sequence.
                - **Emission Model ($B$):** Multivariate Gaussian probability density $\\mathcal{N}(O_t \\mid \\mu_j, \\Sigma_j)$ per activity state in scaled/PCA feature space.
                - **Viterbi Decoding:** Dynamic programming in log-space finds $S^* = \\arg\\max_S P(S_1, \\dots, S_T \\mid O_1, \\dots, O_T)$ in $O(N^2 \\cdot T)$ time.
                """
            )


if __name__ == "__main__":
    main()
