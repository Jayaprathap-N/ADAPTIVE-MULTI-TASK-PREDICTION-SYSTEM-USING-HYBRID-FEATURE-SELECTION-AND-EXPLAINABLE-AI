from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.units import cm
import os


def create_pdf_report(report_path, context, feature_importance_img, shap_summary_img, shap_waterfall_img):
    """
    Creates a simple academic PDF report with:
    - dataset summary
    - feature selection summary
    - model performance
    - sample prediction + probability
    - SHAP impacts list
    - embeds charts/images
    """

    c = canvas.Canvas(report_path, pagesize=A4)
    width, height = A4

    y = height - 2 * cm

    # Title
    c.setFont("Helvetica-Bold", 12)
    c.drawString(2 * cm, y, context.get("project_title", "Explainable AI Report"))
    y -= 1.0 * cm

    # Summary
    c.setFont("Helvetica", 10)
    c.drawString(2 * cm, y, f"Task Type: {context['task_type']}")
    y -= 0.6 * cm
    c.drawString(2 * cm, y, f"Dataset: Rows={context['dataset_rows']}  Columns={context['dataset_cols']}")
    y -= 0.6 * cm
    c.drawString(2 * cm, y, f"Original Features: {context['original_features']}   Selected Features: {context['selected_features']}")
    y -= 0.6 * cm
    c.drawString(2 * cm, y, f"Performance (CV): {context['performance']}")
    y -= 0.8 * cm

    # Sample prediction info
    c.setFont("Helvetica-Bold", 10)
    c.drawString(2 * cm, y, "Sample Prediction (Row 1):")
    y -= 0.6 * cm

    c.setFont("Helvetica", 10)
    c.drawString(2 * cm, y, f"Predicted Output: {context['sample_pred']}")
    y -= 0.6 * cm

    if context.get("sample_proba") is not None:
        c.drawString(2 * cm, y, f"Prediction Confidence (probability): {context['sample_proba']:.4f}")
        y -= 0.8 * cm
    else:
        y -= 0.2 * cm

    # SHAP impacts list
    c.setFont("Helvetica-Bold", 10)
    c.drawString(2 * cm, y, "Top SHAP Feature Impacts (Local Explanation):")
    y -= 0.6 * cm

    c.setFont("Helvetica", 9)
    for feat, val in context.get("shap_impacts", []):
        sign = "+" if val >= 0 else ""
        c.drawString(2 * cm, y, f"{feat}  →  {sign}{val:.4f}")
        y -= 0.45 * cm
        if y < 4 * cm:
            c.showPage()
            y = height - 2 * cm
            c.setFont("Helvetica", 9)

    # New page for images
    c.showPage()
    y = height - 2 * cm

    c.setFont("Helvetica-Bold", 11)
    c.drawString(2 * cm, y, "Explainability Visualizations")
    y -= 1.0 * cm

    # Helper to draw images if present
    def draw_img(img_path, title):
        nonlocal y
        if img_path and os.path.exists(img_path):
            c.setFont("Helvetica-Bold", 10)
            c.drawString(2 * cm, y, title)
            y -= 0.5 * cm
            c.drawImage(img_path, 2 * cm, y - 10 * cm, width=17 * cm, height=10 * cm, preserveAspectRatio=True, anchor='c')
            y -= 11 * cm
        else:
            c.setFont("Helvetica", 10)
            c.drawString(2 * cm, y, f"{title} (image not found)")
            y -= 1 * cm

        if y < 4 * cm:
            c.showPage()
            y = height - 2 * cm

    draw_img(feature_importance_img, "Feature Importance (Top 10)")
    draw_img(shap_summary_img, "SHAP Summary Plot (Global)")
    draw_img(shap_waterfall_img, "SHAP Waterfall Plot (Local)")

    c.save()