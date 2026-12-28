import json

import numpy as np
import pandas as pd
import streamlit as st

from tabs.utils import zero_column_names, before_after_table
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


LOWER_IS_BETTER = ("ERROR", "MSE", "RMSE", "MAE", "LOSS")


def _build_comparison(training_results):
    rows = []

    for name, res in training_results.items():
        row = {"Model": name}

        for key, value in (res.get("metrics") or {}).items():
            if isinstance(value, (int, float, np.number)):
                row[key.upper()] = round(float(value), 4)

        rows.append(row)

    return pd.DataFrame(rows).set_index("Model")


def _build_cv_comparison(training_results, result_key):
    rows = []

    for name, res in training_results.items():
        metrics = res.get(result_key) or {}
        if not metrics:
            continue

        row = {"Model": name}
        for key, value in metrics.items():
            if isinstance(value, (int, float, np.number)):
                row[key.upper()] = round(float(value), 4)
        if len(row) > 1:
            rows.append(row)

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index("Model")


def _lower_is_better(metric_name):
    return any(word in metric_name for word in LOWER_IS_BETTER)


def _show_comparison(training_results):
    st.subheader("Model Selection by Training Cross-Validation")

    comparison = _build_cv_comparison(training_results, "cv_metrics")

    if comparison.empty:
        st.info("No training cross-validation scores are available to rank models.")
        return

    metric = st.selectbox(
        "Rank models by training CV metric",
        comparison.columns.tolist(),
        key="insights_rank_metric"
    )

    ascending = _lower_is_better(metric)
    ranked = comparison.sort_values(metric, ascending=ascending)

    best_name = ranked.index[0]
    best_value = ranked.iloc[0][metric]

    standard_deviations = _build_cv_comparison(training_results, "cv_std_metrics")
    standard_deviation = (
        standard_deviations.loc[best_name, metric]
        if best_name in standard_deviations.index and metric in standard_deviations.columns
        else None
    )
    st.success(
        f"Best model by training CV {metric}: **{best_name}** ({best_value})"
        + (f", standard deviation {standard_deviation}" if standard_deviation is not None else "")
    )
    st.caption("Scores are averaged across folds made from the training split.")

    st.dataframe(ranked, width="stretch")

    st.bar_chart(comparison[metric])

    test_comparison = _build_comparison(training_results)
    if not test_comparison.empty:
        st.markdown("Held-out test metrics")
        st.dataframe(test_comparison, width="stretch")


def _show_confusion_matrix(training_results):
    st.subheader("Confusion Matrix")

    model_name = st.selectbox(
        "Model",
        list(training_results.keys()),
        key="insights_cm_model"
    )

    normalize = st.checkbox(
        "Normalize (show percentages per true class)",
        value=False,
        key="insights_cm_normalize"
    )

    res = training_results[model_name]

    try:
        y_pred = res["model"].predict(res["X_test"])

        cm = confusion_matrix(
            res["y_test"],
            y_pred,
            normalize="true" if normalize else None
        )

        labels = np.unique(np.concatenate([np.asarray(res["y_test"]), np.asarray(y_pred)]))

        fig, ax = plt.subplots(figsize=(7, 6))

        ConfusionMatrixDisplay(
            cm,
            display_labels=labels
        ).plot(
            ax=ax,
            cmap="Blues",
            values_format=".2f" if normalize else "d",
            colorbar=False
        )

        ax.set_title(f"Confusion Matrix: {model_name}")

        st.pyplot(fig)
        plt.close(fig)

    except Exception as e:
        st.error(f"Could not draw confusion matrix: {e}")


def _get_importance(model, feature_names):
    # Works for plain estimators and sklearn Pipelines
    estimator = model

    if hasattr(model, "steps"):
        estimator = model.steps[-1][1]

    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_)

    elif hasattr(estimator, "coef_"):
        values = np.abs(np.asarray(estimator.coef_))

        if values.ndim > 1:
            values = values.mean(axis=0)

    else:
        return None

    if len(values) != len(feature_names):
        return None

    return pd.Series(values, index=feature_names).sort_values(ascending=False)


def _show_feature_importance(training_results):
    st.subheader("Feature Importance")

    model_name = st.selectbox(
        "Model ",
        list(training_results.keys()),
        key="insights_fi_model"
    )

    res = training_results[model_name]
    X_test = res["X_test"]

    if hasattr(X_test, "columns"):
        feature_names = list(X_test.columns)
    else:
        feature_names = [f"feature_{i}" for i in range(np.asarray(X_test).shape[1])]

    importance = _get_importance(res["model"], feature_names)

    if importance is None:
        st.info(
            f"{model_name} does not expose feature importance. "
            "Try a tree-based model or Logistic Regression."
        )
        return

    top_n = st.slider(
        "Top features to show",
        min_value=3,
        max_value=min(30, len(importance)),
        value=min(15, len(importance)),
        key="insights_fi_top_n"
    )

    top = importance.head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(7, max(3, top_n * 0.35)))
    ax.barh(top.index.astype(str), top.values)
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {top_n} features: {model_name}")

    st.pyplot(fig)
    plt.close(fig)


def _show_ai_explanation(training_results, problem_type):
    st.subheader("AI Explanation of Results")

    comparison = _build_comparison(training_results)

    results_text = (
        f"Problem type: {problem_type}\n"
        f"Results (test set):\n{comparison.to_string()}"
    )

    ba_table = before_after_table(training_results)

    if ba_table is not None:
        results_text += (
            "\nBefore vs after preprocessing (same models):\n"
            f"{ba_table.to_string(index=False)}"
        )

    zero_columns = zero_column_names(st.session_state.get("ml_plan"))

    if zero_columns:
        results_text += (
            "\nPreprocessing note: impossible zeros in "
            f"{', '.join(zero_columns)} were replaced with the median."
        )

    signature = json.dumps(comparison.to_dict(), sort_keys=True)

    if st.button("Explain Results", key="insights_explain"):
        try:
            from agent import explain_results

            with st.spinner("Nemotron is analysing your results..."):
                text = explain_results(results_text)

            st.session_state.ai_explanation = (signature, text)

        except Exception as e:
            st.error(f"Could not get AI explanation: {e}")

    saved = st.session_state.get("ai_explanation")

    # Show only if it belongs to the current results
    if saved and saved[0] == signature:
        st.markdown(saved[1])


def _show_before_after(training_results):
    table = before_after_table(training_results)

    if table is None:
        return

    st.subheader("Before vs After Preprocessing")

    metrics = list(dict.fromkeys(table["Metric"]))

    metric = st.selectbox("Metric", metrics, key="insights_ba_metric")

    subset = table[table["Metric"] == metric].set_index("Model")[["Before", "After"]]

    st.bar_chart(subset)

    st.dataframe(table, width="stretch", hide_index=True)


def _show_preprocessing_report():
    report = st.session_state.get("preprocessing_report")

    if not report:
        return

    st.subheader("Preprocessing Report")

    st.markdown(report)


def render_insights(training_results, problem_type):
    if not training_results:
        st.info("Train models in the 'Train & Evaluate' tab first.")
        return

    _show_comparison(training_results)

    _show_before_after(training_results)

    _show_preprocessing_report()

    st.divider()

    if "class" in str(problem_type).lower():
        _show_confusion_matrix(training_results)

    _show_feature_importance(training_results)

    st.divider()

    _show_ai_explanation(training_results, problem_type)
