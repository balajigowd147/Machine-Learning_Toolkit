import numpy as np
import pandas as pd
import streamlit as st

from tabs.utils import (
    zero_column_names,
    build_preprocessing_report,
    before_after_table,
    sanitize_plan,
)

from machine_learning_toolkit.feature_engineering.registry import (
    FEATURE_ENGINEERING_REGISTRY,
)
from machine_learning_toolkit.models.registry import (
    CLASSIFICATION_MODELS,
    REGRESSION_MODELS,
)
from machine_learning_toolkit.model_validation.registry import (
    REGRESSION_METRICS,
    CLASSIFICATION_METRICS,
)
from machine_learning_toolkit.executor import (
    execute_preprocessing,
    execute_model,
    execute_metrics,
)


def _apply_zero_as_missing(df, ml_plan, target):
    """Replace impossible zeros (chosen by the AI) with the column median."""
    columns = [
        c for c in zero_column_names(ml_plan)
        if c in df.columns
        and c != target
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    if not columns:
        return df, []

    cleaned = df.copy()

    for column in columns:
        cleaned[column] = cleaned[column].replace(0, np.nan)
        cleaned[column] = cleaned[column].fillna(cleaned[column].median())

    return cleaned, columns


def _baseline_frame(df, target):
    """Raw data for the 'before' run: numeric feature columns only,
    rows with missing values dropped, nothing else changed."""
    feature_columns = [
        c for c in df.select_dtypes(include="number").columns if c != target
    ]

    ignored = [c for c in df.columns if c != target and c not in feature_columns]

    if not feature_columns:
        return None, ignored, 0

    frame = df[feature_columns + [target]]
    rows_before = len(frame)
    frame = frame.dropna()

    return frame, ignored, rows_before - len(frame)


def _model_options(problem_type, recommended):
    registry = (
        CLASSIFICATION_MODELS
        if "class" in str(problem_type).lower()
        else REGRESSION_MODELS
    )

    try:
        registry_names = list(registry.keys())
    except Exception:
        registry_names = []

    options = list(recommended)
    options += [m for m in registry_names if m not in options]

    return options


def _show_preprocessing(df, processed_df):
    st.success("AI preprocessing completed.")

    col1, col2 = st.columns(2)
    col1.metric("Original Rows", df.shape[0])
    col2.metric("Processed Rows", processed_df.shape[0])
    col1.metric("Original Columns", df.shape[1])
    col2.metric("Processed Columns", processed_df.shape[1])

    with st.expander("🔍 Processed Dataset Details"):
        st.write("Processed columns:")
        st.write(processed_df.columns.tolist())

        non_numeric = (
            processed_df.select_dtypes(include=["object", "category"])
            .columns.tolist()
        )

        st.write("Remaining non-numeric columns:")

        if non_numeric:
            st.error(non_numeric)
        else:
            st.success("All feature columns are numeric.")

        st.dataframe(processed_df.head(10), width="stretch")


def _show_metrics(metrics):
    if not metrics:
        return

    metric_columns = st.columns(len(metrics))

    for column, (metric_name, value) in zip(metric_columns, metrics.items()):
        if isinstance(value, (int, float)):
            column.metric(metric_name.upper(), f"{value:.4f}")
        else:
            column.metric(metric_name.upper(), str(value))


def _train_one(frame, target, model_name, problem_type, ml_plan):
    model, X_test, y_test = execute_model(
        frame,
        target,
        model_name,
        problem_type,
        CLASSIFICATION_MODELS,
        REGRESSION_MODELS,
    )

    metrics = execute_metrics(
        model,
        X_test,
        y_test,
        problem_type,
        ml_plan.get("metrics", []),
        CLASSIFICATION_METRICS,
        REGRESSION_METRICS,
    )

    return model, X_test, y_test, metrics

def render(df, target):
    st.header("🤖 Train & Evaluate Models")

    ml_plan = st.session_state.ml_plan
    raw_plan = st.session_state.raw_plan

    if not ml_plan:
        st.info("Run AI Analysis first.")
        return

    if not raw_plan:
        st.info("Run AI Analysis again.")
        return

    # Fix common AI mistakes (e.g. zero_as_missing listed as an operation)
    ml_plan = sanitize_plan(ml_plan)
    raw_plan = sanitize_plan(raw_plan)

    problem_type = ml_plan.get("problem", {}).get("type")
    recommended_models = ml_plan.get("models", [])

    if not recommended_models:
        st.warning("No models were recommended by the AI.")
        return
    
    st.subheader("Choose models to train")

    options = _model_options(problem_type, recommended_models)

    selected_models = st.multiselect(
        "Models",
        options=options,
        default=recommended_models,
        format_func=lambda m: f"⭐ {m}" if m in recommended_models else m,
        key=f"model_select_{problem_type}_{'|'.join(recommended_models)}",
    )

    st.caption(
        "⭐ = recommended by the AI (all pre-selected). Remove any you don't "
        "want, or add other models from the list. If you clear the list, all "
        "AI-recommended models are trained."
    )

    compare_baseline = st.checkbox(
        "Also train on the raw data to compare accuracy before vs after "
        "preprocessing",
        value=True,
        key="compare_baseline",
    )

    st.divider()

    if not st.button("🚀 Train Selected Models", type="primary"):
        return

    models_to_train = selected_models or list(recommended_models)

    if not selected_models:
        st.info("No models selected, so all AI-recommended models will be trained.")

    try:

        clean_df, zero_columns = _apply_zero_as_missing(df, ml_plan, target)

        with st.spinner("Executing AI preprocessing..."):
            processed_df = execute_preprocessing(
                clean_df, raw_plan, FEATURE_ENGINEERING_REGISTRY
            )

        st.session_state.processed_df = processed_df

        _show_preprocessing(df, processed_df)

        report = build_preprocessing_report(
            df, clean_df, processed_df, ml_plan, target, zero_columns
        )

        st.session_state.preprocessing_report = report

        with st.expander("📝 Preprocessing report: what we did and why", expanded=True):
            st.markdown(report)

        baseline_df = None

        if compare_baseline:
            baseline_df, ignored, dropped_rows = _baseline_frame(df, target)

            if baseline_df is None:
                st.info("Baseline comparison skipped: no numeric feature columns in the raw data.")
            else:
                note = (
                    "**Before** = the same models on the raw numeric columns "
                    f"({baseline_df.shape[1] - 1} features)"
                )
                if ignored:
                    note += f", ignoring {len(ignored)} non-numeric column(s)"
                if dropped_rows:
                    note += f", dropping {dropped_rows:,} rows with missing values"
                st.caption(note + ". **After** = the AI-preprocessed data.")

        st.subheader("📊 Model Results")

        # Clear old results so only this run is kept
        st.session_state.training_results = {}

        for model_name in models_to_train:
            st.divider()
            st.subheader(model_name)

            try:
                with st.spinner(f"Training {model_name}..."):
                    model, X_test, y_test, metrics = _train_one(
                        processed_df, target, model_name, problem_type, ml_plan
                    )

                baseline_metrics = None
                baseline_error = None

                if baseline_df is not None:
                    try:
                        with st.spinner(f"Training {model_name} on raw data..."):
                            *_, baseline_metrics = _train_one(
                                baseline_df, target, model_name, problem_type, ml_plan
                            )
                    except Exception as baseline_exc:
                        baseline_error = str(baseline_exc)

                st.session_state.training_results[model_name] = {
                    "model": model,
                    "X_test": X_test,
                    "y_test": y_test,
                    "metrics": metrics,
                    "baseline_metrics": baseline_metrics,
                }

                st.success(f"{model_name} trained successfully.")
                _show_metrics(metrics)

                if baseline_error:
                    st.caption(f"Raw-data baseline failed for this model: {baseline_error}")

                st.write(f"Training rows: {len(processed_df) - len(X_test)}")
                st.write(f"Testing rows: {len(X_test)}")

            except Exception as model_error:
                st.error(f"❌ {model_name} failed: {model_error}")
                st.exception(model_error)


        table = before_after_table(st.session_state.training_results)

        if table is not None:
            st.divider()
            st.subheader("📈 Before vs After Preprocessing")
            st.dataframe(table, width="stretch", hide_index=True)
            st.caption(
                "Test sets are small and the split may differ between the two "
                "runs, so treat small differences as noise."
            )

    except Exception as pipeline_error:
        st.error(f"❌ ML pipeline failed: {pipeline_error}")
        st.exception(pipeline_error)