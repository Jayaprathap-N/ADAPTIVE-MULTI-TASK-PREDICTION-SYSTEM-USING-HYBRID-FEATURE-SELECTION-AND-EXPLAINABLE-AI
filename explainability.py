import os
import numpy as np

# ✅ Avoid Tkinter/GUI issues in Flask
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import shap


# --------------------------------------------------
# Feature Importance Plot
# --------------------------------------------------
def generate_feature_importance_plot(importance_df):
    """
    importance_df must have columns: ['feature', 'importance']
    """
    os.makedirs("static", exist_ok=True)

    top = importance_df.head(10)

    plt.figure(figsize=(8, 5))
    plt.barh(top["feature"][::-1], top["importance"][::-1])
    plt.xlabel("Importance Score")
    plt.title("Top 10 Feature Importances")
    plt.tight_layout()

    path = os.path.join("static", "feature_importance.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()

    return path


# --------------------------------------------------
# SHAP Plots (Global Summary + Local Waterfall)
# --------------------------------------------------
def generate_shap_plots(model, X_selected, task_type):
    """
    Creates:
    ✅ shap_summary.png  (global explanation)
    ✅ shap_waterfall.png (local explanation for row 0)

    Robust for:
    - Regression (single output)
    - Binary classification
    - Multi-class classification
    """

    os.makedirs("static", exist_ok=True)

    # Background sample for SHAP speed
    X_bg = X_selected.sample(min(200, len(X_selected)), random_state=42)
    X_one = X_selected.iloc[[0]]

    explainer = shap.TreeExplainer(model)

    # Use explainer() -> Explanation object (best for compatibility)
    exp_bg = explainer(X_bg)
    exp_one = explainer(X_one)

    values_bg = exp_bg.values
    values_one = exp_one.values
    base_vals = exp_one.base_values  # could be scalar, (1,), (k,), (1,k)

    # ✅ Multi-output / multiclass case: (n, f, k)
    if values_bg.ndim == 3:
        k = values_bg.shape[2]
        out_idx = 1 if k > 1 else 0  # prefer class 1 if exists

        values_bg_2d = values_bg[:, :, out_idx]      # (n, f)
        values_one_1d = values_one[0, :, out_idx]    # (f,)

        b = np.array(base_vals)
        if b.ndim == 2:          # (1, k)
            base_value_scalar = float(b[0, out_idx])
        elif b.ndim == 1:        # (k,)
            base_value_scalar = float(b[out_idx])
        else:                    # scalar
            base_value_scalar = float(b)

    else:
        # ✅ Single-output: (n, f)
        values_bg_2d = values_bg
        values_one_1d = values_one[0]

        b = np.array(base_vals)
        if b.ndim >= 1:
            base_value_scalar = float(b[0])
        else:
            base_value_scalar = float(b)

    # ------------------ 1) SHAP Summary Plot ------------------
    summary_path = os.path.join("static", "shap_summary.png")
    plt.figure(figsize=(9, 5))
    shap.summary_plot(values_bg_2d, X_bg, show=False)
    plt.tight_layout()
    plt.savefig(summary_path, bbox_inches="tight")
    plt.close()

    # ------------------ 2) SHAP Waterfall Plot ------------------
    waterfall_path = os.path.join("static", "shap_waterfall.png")

    local_exp = shap.Explanation(
        values=values_one_1d,
        base_values=base_value_scalar,
        data=X_one.iloc[0].values,
        feature_names=list(X_one.columns),
    )

    plt.figure(figsize=(9, 5))
    shap.plots.waterfall(local_exp, show=False)
    plt.tight_layout()
    plt.savefig(waterfall_path, bbox_inches="tight")
    plt.close()

    return summary_path, waterfall_path


# --------------------------------------------------
# Local SHAP Impacts List (Tenure -> -0.42 style)
# --------------------------------------------------
def get_local_shap_impacts(model, X_selected, row_index=0, top_k=10):
    """
    Returns list of tuples: [(feature, shap_value), ...]
    Example:
        Tenure -> -0.42
        MonthlyCharges -> +0.63
    """

    X_one = X_selected.iloc[[row_index]]

    explainer = shap.TreeExplainer(model)
    exp = explainer(X_one)

    values = exp.values

    # multiclass: (1, f, k)
    if values.ndim == 3:
        k = values.shape[2]
        out_idx = 1 if k > 1 else 0
        shap_vals = values[0, :, out_idx]
    else:
        shap_vals = values[0]

    impacts = list(zip(X_one.columns.tolist(), shap_vals.tolist()))
    impacts.sort(key=lambda x: abs(x[1]), reverse=True)

    return impacts[:top_k]