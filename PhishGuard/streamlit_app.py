import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

from url_analysis import analyze_url


PROJECT_DIR = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_DIR / "dataset_full.csv"
RESULTS_DIR = PROJECT_DIR / "comparison_results"
METRICS_PATH = RESULTS_DIR / "metrics.json"
TRAINING_SCRIPT = PROJECT_DIR / "phishing_dl_comparison.py"

METRIC_COLUMNS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1 score",
    "auc_roc": "ROC AUC",
    "avg_precision": "PR AUC",
}
CHARTS = [
    ("01_metrics_bar", "Metric comparison"),
    ("02_roc_curves", "ROC curves"),
    ("03_pr_curves", "Precision-recall curves"),
    ("04_confusion_matrices", "Confusion matrices"),
    ("05_loss_curves", "Training and validation loss"),
    ("06_auc_convergence", "Validation AUC by epoch"),
    ("07_radar_chart", "Multi-metric radar"),
    ("08_efficiency_bubble", "Training time and performance"),
]

st.set_page_config(
    page_title="PhishGuard | URL checker",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 2rem; padding-bottom: 3rem; }
      .hero {
        background: #142d28;
        border-left: 5px solid #a9e34b;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.4rem;
        color: #f5f7f2;
      }
      .hero h1 { margin: 0; font-size: 2rem; color: #f5f7f2; }
      .hero p { margin: .45rem 0 0; color: #c7d5ce; }
      [data-testid="stMetric"] {
        background: #f4f6f1;
        border-top: 3px solid #a9e34b;
        padding: .8rem 1rem;
      }
      div[data-testid="stMetricValue"] { color: #142d28; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_dataset(csv_path: str, modified_at: float) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def read_metrics() -> list[dict]:
    if not METRICS_PATH.is_file():
        return []
    try:
        with METRICS_PATH.open(encoding="utf-8") as metrics_file:
            metrics = json.load(metrics_file)
    except (OSError, json.JSONDecodeError) as error:
        st.error(f"Could not read the saved metrics: {error}")
        return []
    if not isinstance(metrics, list):
        st.error("The metrics file has an unexpected format; expected a list of model results.")
        return []
    return [item for item in metrics if isinstance(item, dict)]


def get_dataset() -> pd.DataFrame | None:
    if not DATASET_PATH.is_file():
        st.warning(f"Dataset not found: `{DATASET_PATH.name}`. Place it beside this app to enable dataset details and training.")
        return None
    try:
        return load_dataset(str(DATASET_PATH), DATASET_PATH.stat().st_mtime)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
        st.error(f"Could not load the dataset: {error}")
        return None


def run_training() -> None:
    if not TRAINING_SCRIPT.is_file():
        st.sidebar.error(f"Training script not found: {TRAINING_SCRIPT.name}")
        return
    with st.spinner("Training all four models and regenerating comparison charts. This may take several minutes..."):
        try:
            result = subprocess.run(
                [sys.executable, str(TRAINING_SCRIPT)],
                cwd=PROJECT_DIR,
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError as error:
            st.session_state["training_result"] = {"returncode": 1, "output": str(error)}
            return
    st.session_state["training_result"] = {
        "returncode": result.returncode,
        "output": (result.stdout + "\n" + result.stderr).strip(),
    }


with st.sidebar:
    st.markdown("## PhishGuard")
    page = st.radio("Workspace", ["Check a URL", "Overview", "Model comparison", "Dataset", "Charts"], label_visibility="collapsed")
    st.divider()
    st.caption("Experiment controls")
    if st.button("Run all four models", type="primary", use_container_width=True):
        run_training()
    if st.button("Refresh saved results", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    if "training_result" in st.session_state:
        training_result = st.session_state["training_result"]
        if training_result["returncode"] == 0:
            st.success("Training completed. Metrics and charts have been updated.")
        else:
            st.error("Training failed. See the run output below.")
        with st.expander("Latest training output"):
            st.code(training_result["output"][-12000:] or "The training process returned no output.", language="text")
    st.divider()
    st.caption("Four deep-learning models | CSV classification benchmark")


st.markdown(
    """
        <div class="hero">
            <h1>Phishing URL check</h1>
            <p>Check a website address for common phishing patterns.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

metrics = read_metrics()
dataset = get_dataset() if page in ("Overview", "Dataset") else None

if not metrics:
    st.info("No saved model results are available yet. Use **Run all four models** in the sidebar to train and generate them.")
else:
    metrics_frame = pd.DataFrame(metrics)
    if "name" not in metrics_frame or "auc_roc" not in metrics_frame:
        st.error("The saved metrics are missing required model or ROC AUC fields.")
        metrics = []

if page == "Check a URL":
    st.subheader("Check a website address")
    st.write("Paste a URL to check for common phishing patterns.")
    with st.form("url_check_form"):
        url_input = st.text_input("Website URL", placeholder="https://example.com/login", label_visibility="collapsed")
        submitted = st.form_submit_button("Check URL", type="primary", use_container_width=True)

    if submitted:
        try:
            st.session_state["url_assessment"] = analyze_url(url_input).as_dict()
            st.session_state.pop("url_error", None)
        except ValueError as error:
            st.session_state.pop("url_assessment", None)
            st.session_state["url_error"] = str(error)

    if st.session_state.get("url_error"):
        st.error(st.session_state["url_error"])

    assessment = st.session_state.get("url_assessment")
    if assessment:
        score_column, verdict_column = st.columns([1, 2])
        score_column.metric("Risk score", f"{assessment['score']} / 100", assessment["risk_level"])
        if assessment["risk_level"] == "High":
            verdict_column.error(assessment["verdict"])
        elif assessment["risk_level"] == "Medium":
            verdict_column.warning(assessment["verdict"])
        else:
            verdict_column.success(assessment["verdict"])

        st.progress(assessment["score"])
        st.caption(assessment["normalized_url"])
        st.subheader("What we noticed")
        if assessment["signals"]:
            for signal in assessment["signals"]:
                st.markdown(f"- {signal}")
        else:
            st.write("No common warning patterns were found in the URL text.")

    st.info("This is a basic URL-pattern check, not a trained-model prediction. The score is not a probability. It does not open the link or check live website reputation, and a low score does not guarantee a site is safe.")

elif page == "Overview":
    if metrics:
        best_auc = max(metrics, key=lambda model: float(model.get("auc_roc", 0)))
        best_f1 = max(metrics, key=lambda model: float(model.get("f1", 0)))
        row_count = f"{len(dataset):,}" if dataset is not None else "Unavailable"
        feature_count = f"{max(len(dataset.columns) - 1, 0)}" if dataset is not None and "phishing" in dataset else "Unavailable"
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Best ROC AUC", f"{float(best_auc['auc_roc']):.3f}", best_auc.get("name", ""))
        col2.metric("Best F1 score", f"{float(best_f1.get('f1', 0)):.3f}", best_f1.get("name", ""))
        col3.metric("Dataset rows", row_count)
        col4.metric("Input features", feature_count)

        st.subheader("At a glance")
        overview_frame = pd.DataFrame(metrics)
        selected_columns = [column for column in ["name", *METRIC_COLUMNS.keys(), "train_time", "params"] if column in overview_frame]
        overview_frame = overview_frame[selected_columns].rename(columns={"name": "Model", **METRIC_COLUMNS, "train_time": "Train time (s)", "params": "Parameters"})
        st.dataframe(overview_frame, hide_index=True, use_container_width=True)
        if "auc_roc" in metrics_frame:
            auc_frame = metrics_frame[["name", "auc_roc"]].set_index("name").rename(columns={"auc_roc": "ROC AUC"})
            st.subheader("ROC AUC by model")
            st.bar_chart(auc_frame, y="ROC AUC", color="#4b8f5a")
    else:
        st.write("Run the comparison to populate this dashboard with model metrics.")

    result_chart = RESULTS_DIR / "01_metrics_bar.png"
    if result_chart.is_file():
        st.subheader("Saved evaluation summary")
        st.image(str(result_chart), use_container_width=True)

elif page == "Model comparison":
    if not metrics:
        st.info("Train the models to see a detailed comparison.")
    else:
        model_names = [str(model.get("name", f"Model {index + 1}")) for index, model in enumerate(metrics)]
        selected_name = st.selectbox("Select model", model_names)
        selected = next(model for model in metrics if model.get("name") == selected_name)
        selected_metrics = st.columns(4)
        for column, metric_key in zip(selected_metrics, ("accuracy", "precision", "recall", "f1")):
            column.metric(METRIC_COLUMNS[metric_key], f"{float(selected.get(metric_key, 0)):.3f}")
        col1, col2 = st.columns(2)
        col1.metric("ROC AUC", f"{float(selected.get('auc_roc', 0)):.4f}")
        col2.metric("PR AUC", f"{float(selected.get('avg_precision', 0)):.4f}")
        col3, col4 = st.columns(2)
        col3.metric("Training time", f"{float(selected.get('train_time', 0)):.1f} s")
        col4.metric("Parameters", f"{int(selected.get('params', 0)):,}")

        comparison = pd.DataFrame(metrics).set_index("name")
        chart_metrics = [key for key in METRIC_COLUMNS if key in comparison]
        st.subheader("All model metrics")
        st.bar_chart(comparison[chart_metrics], color=["#4b8f5a", "#e07a5f", "#5b84b1", "#d4a72c", "#508f89", "#9a6fb0"][:len(chart_metrics)])
        st.dataframe(pd.DataFrame(metrics).rename(columns={"name": "Model", **METRIC_COLUMNS, "train_time": "Train time (s)", "params": "Parameters"}), hide_index=True, use_container_width=True)

elif page == "Dataset":
    if dataset is None:
        st.info("The dataset is required for this view. Place `dataset_full.csv` beside `streamlit_app.py`.")
    else:
        st.subheader("Dataset profile")
        col1, col2, col3 = st.columns(3)
        col1.metric("Rows", f"{len(dataset):,}")
        col2.metric("Columns", f"{len(dataset.columns):,}")
        col3.metric("Missing values", f"{int(dataset.isna().sum().sum()):,}")
        if "phishing" in dataset:
            counts = dataset["phishing"].value_counts(dropna=False).sort_index()
            labels = {0: "Legitimate", 1: "Phishing"}
            counts.index = [labels.get(value, str(value)) for value in counts.index]
            left, right = st.columns([1, 2])
            left.subheader("Target distribution")
            left.bar_chart(counts.rename("Records"), color="#e07a5f")
            right.subheader("Feature summary")
            right.write(f"Target column: `phishing` | {len(dataset.columns) - 1} input features")
            right.dataframe(dataset.drop(columns=["phishing"]).describe().T, use_container_width=True)
        else:
            st.warning("The expected `phishing` target column is missing from this CSV.")
        st.subheader("Sample records")
        st.dataframe(dataset.head(25), hide_index=True, use_container_width=True)

elif page == "Charts":
    available_charts = [(RESULTS_DIR / f"{filename}.png", title) for filename, title in CHARTS]
    available_charts = [(path, title) for path, title in available_charts if path.is_file()]
    if not available_charts:
        st.info("No saved charts found. Run the model comparison to generate the evaluation plots.")
    else:
        for start in range(0, len(available_charts), 2):
            columns = st.columns(2)
            for column, (chart_path, title) in zip(columns, available_charts[start:start + 2]):
                with column:
                    st.subheader(title)
                    st.image(str(chart_path), use_container_width=True)