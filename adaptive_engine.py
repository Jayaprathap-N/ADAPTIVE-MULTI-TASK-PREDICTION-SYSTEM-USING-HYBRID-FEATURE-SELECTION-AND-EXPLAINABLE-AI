import pandas as pd
from feature_selector import hybrid_feature_selection
from model_trainer import train_model


def detect_task_type(df):
    y = df.iloc[:, -1].dropna()

    if y.dtype == "object" or str(y.dtype) == "category":
        return "classification"

    if y.dtype == "bool":
        return "classification"

    if pd.api.types.is_numeric_dtype(y):
        unique_count = y.nunique()
        total_count = len(y)
        unique_ratio = unique_count / max(total_count, 1)

        if unique_count <= 15 or unique_ratio < 0.05:
            return "classification"

        return "regression"

    return "classification"


def run_adaptive_pipeline(df):

    task_type = detect_task_type(df)

    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    # Convert categorical features
    X = pd.get_dummies(X, drop_first=True)

    original_feature_count = X.shape[1]
    dataset_shape = df.shape

    if task_type == "classification":
        y = y.astype("category").cat.codes

    X_selected, importance_df = hybrid_feature_selection(X, y, task_type)

    selected_feature_count = X_selected.shape[1]

    model, performance = train_model(X_selected, y, task_type)

    return {
        "task_type": task_type,
        "model": model,
        "performance": performance,
        "feature_importance": importance_df,
        "original_features": original_feature_count,
        "selected_features": selected_feature_count,
        "dataset_shape": dataset_shape,
        "X_selected": X_selected
    }