# 🛡️ PhishGuard

**Check URLs for common phishing patterns and compare deep-learning classifiers in one Streamlit app.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB) ![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B) ![PyTorch](https://img.shields.io/badge/PyTorch-models-EE4C2C)

[Features](#-features) · [Workflow](#-workflow) · [Quick start](#-quick-start) · [Training](#-training) · [Limitations](#-limitations)

> [!IMPORTANT]
> The URL checker is **rule-based** and does not use the trained models. It reads only the URL text and never visits the website.

## ✨ Features

| Feature | What it does |
|---|---|
| 🔗 URL checker | Gives a heuristic risk score and the patterns behind it |
| 📊 Model dashboard | Compares four deep-learning classifiers using saved metrics and charts |
| 🗂️ Dataset explorer | Shows target distribution, feature summary and sample records |

## 🔄 Workflow

```mermaid
flowchart TD
    U([👤 User]) --> APP[Streamlit app]

    subgraph CHECK[URL check]
        A[Enter URL] --> B[Apply pattern rules] --> C[Risk score and reasons]
    end

    subgraph BENCH[Model benchmark]
        D[(dataset_full.csv)] --> E[Drop missing values]
        E --> F[Stratified train, validation, test split]
        F --> G[Train and evaluate 4 models]
        G --> H[Saved metrics and charts]
    end

    APP --> A
    APP --> H
```

## 🚀 Quick start

**Requires:** Python 3.10 or newer. Run these from the repository root.

**Linux / macOS**

```bash
cd PhishGuard
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

**Windows (PowerShell)**

```powershell
cd PhishGuard
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

Then open the address Streamlit prints, usually `http://localhost:8501`.

## 🧭 Dashboard pages

| Page | Shows |
|---|---|
| **Check a URL** | Risk score and contributing URL patterns |
| **Overview** | Saved metric summary, plus dataset dimensions if the dataset is present |
| **Model comparison** | Evaluation metrics for the four classifiers |
| **Dataset** | Target distribution, features and samples (needs `dataset_full.csv`) |
| **Charts** | Saved evaluation charts |

## 🧠 Training

Starting the app does **not** train models. Click **Run all four models** in the sidebar, or run this inside `PhishGuard/`:

```bash
python phishing_dl_comparison.py
```

- All four models train from scratch, and metrics and charts in `comparison_results/` are regenerated.
- Model weights are not saved for URL predictions.
- CUDA is used if available; otherwise training runs on CPU and may take several minutes.

## 📄 Dataset format

Place `dataset_full.csv` in `PhishGuard/`. It needs:

- A binary `phishing` target column
- 111 numeric input features

Rows with missing values are dropped.

## 📁 Project structure

```text
repository-root/
├── README.md
└── PhishGuard/
    ├── comparison_results/        # Saved metrics and charts
    ├── dataset_full.csv           # Input dataset
    ├── phishing_dl_comparison.py  # Training and evaluation
    ├── requirements.txt
    ├── streamlit_app.py           # Dashboard
    └── url_analysis.py            # Rule-based URL checker
```

## ⚠️ Limitations

- The URL score is **not a probability**.
- No reputation or live checks are performed.
- A low score does not guarantee a site is safe.
