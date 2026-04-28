import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold


def hybrid_feature_selection(X, y, task_type):
    """
    Hybrid Feature Selection:
    1) Filter method: VarianceThreshold
    2) Embedded method: RandomForest feature importance
    """

    # 1) Filter (variance)
    vt = VarianceThreshold(threshold=0.0)
    X_vt = vt.fit_transform(X)

    kept_cols = X.columns[vt.get_support()]
    X_vt = pd.DataFrame(X_vt, columns=kept_cols)

    # 2) Embedded (RF importance)
    if task_type == "classification":
        rf = RandomForestClassifier(
            n_estimators=120,
            max_depth=8,
            min_samples_split=5,
            random_state=42
        )
    else:
        rf = RandomForestRegressor(
            n_estimators=120,
            max_depth=8,
            min_samples_split=5,
            random_state=42
        )

    rf.fit(X_vt, y)

    importance_df = pd.DataFrame({
        "feature": X_vt.columns,
        "importance": rf.feature_importances_
    }).sort_values("importance", ascending=False)

    # Select top 70% features automatically
    top_n = max(1, int(len(importance_df) * 0.7))
    selected_features = importance_df.head(top_n)["feature"].tolist()

    X_selected = X_vt[selected_features]

    return X_selected, importance_df