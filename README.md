# Human Activity Recognition Using Hidden Markov Model (Simple Python From Scratch)

A clean, beginner-friendly implementation of **Human Activity Recognition (HAR)** using a **Supervised Gaussian Hidden Markov Model (HMM)** and the **Viterbi algorithm** built completely from scratch with simple Python and NumPy (no `hmmlearn`, `scikit-learn`, or `scipy` black boxes).

## Project Structure

- `step1_load_data.py` — Downloads (if missing) and loads the UCI HAR Dataset (`X_train.txt`, `y_train.txt`, `subject_train.txt`, `X_test.txt`, `y_test.txt`, `subject_test.txt`, `activity_labels.txt`, `features.txt`).
- `step2_preprocess.py` — Checks for missing values, standardizes features from scratch, reduces 561 dimensions via NumPy PCA (95% variance), and splits data into per-participant temporal sequences.
- `step3_hmm_from_scratch.py` — Estimates $\pi$ (initial state probabilities), $A$ (transition matrix), and $B$ (multivariate Gaussian emissions), then decodes activity sequences using the Viterbi dynamic programming algorithm in log-space.
- `step4_evaluate.py` — Computes confusion matrix, accuracy, precision, recall, and F1-score from scratch, and saves visual charts to `outputs/`.
- `app.py` — Interactive Streamlit web app to explore PCA variance, regularization, confusion/transition matrices, and per-subject Viterbi predictions.
- `run_project.py` — Runs all 4 steps end-to-end.
- `test_simple_hmm.py` — Unit tests verifying standardization, sequence grouping, Viterbi decoding, and evaluation metrics.

## How to Run

### 1. Run as a Web App (Streamlit)

```bash
streamlit run app.py
```

### 2. Run in Terminal Step-by-Step

Run each step individually to study it, or run the full pipeline:

```bash
python step1_load_data.py
python step2_preprocess.py
python step3_hmm_from_scratch.py
python step4_evaluate.py
```

Or run everything together:

```bash
python run_project.py
python test_simple_hmm.py
```
