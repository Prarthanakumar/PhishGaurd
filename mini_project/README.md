# PhishGuard Deep-Learning Comparison

PhishGuard is a Streamlit app with a simple URL-pattern checker and a dashboard for reviewing the phishing classification experiment. It compares four tabular deep-learning models and presents their saved evaluation metrics, charts, and dataset profile.

## Models

- Multi-Branch DNN
- CNN-LSTM
- TabTransformer
- ResNet Tabular

The benchmark reports accuracy, precision, recall, F1 score, ROC AUC, PR AUC, training time, and parameter count. The training script also saves ROC and precision-recall curves, confusion matrices, training curves, a radar chart, and an efficiency chart.

## Project files

- `streamlit_app.py`: URL checker, experiment dashboard, and training control
- `url_analysis.py`: local URL parsing and heuristic risk scoring
- `phishing_dl_comparison.py`: data preparation, model training, evaluation, and chart generation
- `dataset_full.csv`: input data; expected label column is `phishing`
- `comparison_results/`: saved metrics and plots
- `requirements.txt`: Python dependencies

## Setup

Use Python 3.10 or newer. From the directory containing these files, create and activate a virtual environment, then install the dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

PyTorch can be installed with a CUDA-specific build when GPU acceleration is needed; otherwise the standard package runs on CPU. Training all four models can take several minutes, especially on CPU.

## Start the dashboard

```powershell
streamlit run streamlit_app.py
```

Streamlit prints a local URL, usually `http://localhost:8501`. The app reads `dataset_full.csv` and `comparison_results/metrics.json` from its own project directory, so it can be launched from another working directory too.

## Dashboard usage

- **Overview** summarizes the best ROC AUC and F1 scores, dataset dimensions, the model score table, and the saved metric chart.
- **Check a URL** checks common patterns such as IP-based hosts, encoded domain names, long or complex addresses, and suspicious redirect parameters. It displays a risk level and the patterns found.
- **Model comparison** shows detailed metrics for a selected model and compares all models.
- **Dataset** shows the target distribution, feature statistics, and a sample of records.
- **Charts** displays the generated evaluation plots.
- **Run all four models** starts a fresh benchmark and regenerates the metrics and plots in `comparison_results/`. It uses the current Python environment and can occupy the Streamlit session until training finishes.
- **Refresh saved results** reloads the dataset and results from disk.

The URL check is a lightweight heuristic based only on the address text. It does not visit the website, query live reputation services, or use the benchmark's trained deep-learning models. Treat results as a quick warning signal, not proof that a site is safe or malicious.

## Data expectations

The CSV must be present beside `streamlit_app.py`, include a `phishing` target column, and contain numeric model features. The existing training pipeline drops rows with missing values and uses a stratified train/validation/test split. Its current preprocessing and model configuration are defined in `phishing_dl_comparison.py`.