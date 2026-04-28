from flask import Flask, render_template, request, send_file
import pandas as pd
import os
from datetime import datetime

from adaptive_engine import run_adaptive_pipeline
from explainability import generate_feature_importance_plot, generate_shap_plots, get_local_shap_impacts
from report_generator import create_pdf_report

app = Flask(__name__)

os.makedirs("static", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# store latest report path (ok for localhost/single user)
LAST_REPORT_PATH = None


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/train", methods=["POST"])
def train():
    global LAST_REPORT_PATH

    try:
        if "file" not in request.files:
            return "Error occurred: No file uploaded"

        file = request.files["file"]
        if file.filename == "":
            return "Error occurred: No selected file"

        df = pd.read_csv(file)

        # Run adaptive pipeline
        results = run_adaptive_pipeline(df)
        model = results["model"]
        X_selected = results["X_selected"]

        # Prediction + probability on one sample row (row 0)
        sample_row = X_selected.iloc[[0]]
        sample_pred = model.predict(sample_row)[0]

        sample_proba = None
        if results["task_type"] == "classification" and hasattr(model, "predict_proba"):
            proba_vec = model.predict_proba(sample_row)[0]
            sample_proba = float(max(proba_vec))  # confidence of predicted class

        # Graphs
        fi_path = generate_feature_importance_plot(results["feature_importance"])
        shap_summary_path, shap_waterfall_path = generate_shap_plots(model, X_selected, results["task_type"])

        # Local SHAP impacts (Top 10 like: Tenure -> -0.42)
        shap_impacts = get_local_shap_impacts(model, X_selected, row_index=0, top_k=10)

        # Create PDF report
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = os.path.join("reports", f"explainable_report_{ts}.pdf")

        report_context = {
            "project_title": "ADAPTIVE MULTI-TASK PREDICTION SYSTEM USING HYBRID FEATURE SELECTION AND EXPLAINABLE AI",
            "task_type": results["task_type"],
            "performance": results["performance"],
            "dataset_rows": results["dataset_shape"][0],
            "dataset_cols": results["dataset_shape"][1],
            "original_features": results["original_features"],
            "selected_features": results["selected_features"],
            "sample_pred": sample_pred,
            "sample_proba": sample_proba,
            "shap_impacts": shap_impacts,
        }

        create_pdf_report(
            report_path=report_path,
            context=report_context,
            feature_importance_img=fi_path,
            shap_summary_img=shap_summary_path,
            shap_waterfall_img=shap_waterfall_path,
        )

        LAST_REPORT_PATH = report_path

        # Pass only filenames to HTML for static images
        return render_template(
            "result.html",
            task_type=results["task_type"],
            performance=results["performance"],
            dataset_shape=results["dataset_shape"],
            original_features=results["original_features"],
            selected_features=results["selected_features"],
            fi_file=os.path.basename(fi_path),
            shap_summary_file=os.path.basename(shap_summary_path),
            shap_waterfall_file=os.path.basename(shap_waterfall_path),
            sample_pred=sample_pred,
            sample_proba=sample_proba,
            shap_impacts=shap_impacts
        )

    except Exception as e:
        return f"Error occurred: {str(e)}"


@app.route("/download_report")
def download_report():
    global LAST_REPORT_PATH
    if not LAST_REPORT_PATH or not os.path.exists(LAST_REPORT_PATH):
        return "No report available yet. Train a dataset first."
    return send_file(LAST_REPORT_PATH, as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True)