# PhishGuard

PhishGuard is a Streamlit application with two separate features:

- A rule-based URL checker that flags common phishing patterns in a URL.
- A dashboard for exploring a dataset and comparing four deep-learning classifiers.

The URL checker does **not** use the benchmark's trained models. It analyzes the URL text only; it does not visit the website or check live reputation.

## Project structure

The application files are in the `PhishGuard/` subfolder:

```text
repository-root/
├── README.md
└── PhishGuard/
    ├── comparison_results/       # Saved metrics and charts
    ├── dataset_full.csv          # Input dataset
    ├── phishing_dl_comparison.py # Training and evaluation script
    ├── requirements.txt
    ├── streamlit_app.py          # Streamlit dashboard
    └── url_analysis.py           # Rule-based URL checker
```

## Requirements

- Python 3.10 or newer
- The packages listed in `PhishGuard/requirements.txt`
- `PhishGuard/dataset_full.csv` for dataset details and model training

The training script uses CUDA when it is available to PyTorch; otherwise, it runs on the CPU.

## Install and run

Open a terminal at the repository root, then follow the instructions for your platform.

### Linux or macOS

```bash
cd PhishGuard
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

### Windows (PowerShell)

```powershell
cd PhishGuard
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

Streamlit prints a local address, usually `http://localhost:8501`. Open it in a browser to use the app.

## Dashboard

Choose a page from the sidebar:

- **Check a URL** — displays a heuristic risk score and the URL patterns that contributed to it.
- **Overview** — summarizes saved model metrics and shows the dataset dimensions when the dataset is available.
- **Model comparison** — displays saved evaluation metrics for the four classifiers.
- **Dataset** — shows the target distribution, feature summary, and sample records. Requires `dataset_full.csv`.
- **Charts** — displays the saved evaluation charts.

### URL-check limitations

The checker scores URL patterns; its score is **not a probability**. It does not open the link, query reputation services, or use a trained model. A low score does not guarantee that a site is safe.

## Training the models

Starting the Streamlit app does **not** train models. To train, click **Run all four models** in the sidebar, or run the script directly from the `PhishGuard/` directory:

```bash
python phishing_dl_comparison.py
```

Each run trains all four models from scratch and regenerates `comparison_results/metrics.json` and the evaluation charts. It does not save model weights for use in URL predictions. Training may take several minutes, particularly on a CPU.

## Dataset format

Place `dataset_full.csv` in the `PhishGuard/` directory, beside `streamlit_app.py`. The current training script expects a binary `phishing` target column and 111 numeric input features. It drops rows with missing values and uses stratified training, validation, and test splits.
