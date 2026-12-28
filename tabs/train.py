import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from tabs.utils import (
    zero_column_names,
    build_preprocessing_report,
    before_after_table,
    lower_is_better,
    sanitize_plan,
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
    execute_preprocessing_split,
    execute_model_pre_split,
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


def _cross_validate_model(
    train_df,
    raw_plan,
    ml_plan,
    target,
    model_name,
    problem_type,
    metrics,
):
    if len(train_df) < 2:
        return {}, {}, 0

    if problem_type == "classification":
        minimum_class_count = int(train_df[target].value_counts().min())
        if minimum_class_count >= 2:
            split_count = min(5, minimum_class_count, len(train_df))
            splitter = StratifiedKFold(
                n_splits=split_count, shuffle=True, random_state=42
            )
            folds = splitter.split(train_df, train_df[target])
        else:
            split_count = min(5, len(train_df))
            splitter = KFold(n_splits=split_count, shuffle=True, random_state=42)
            folds = splitter.split(train_df)
    else:
        split_count = min(5, len(train_df))
        splitter = KFold(n_splits=split_count, shuffle=True, random_state=42)
        folds = splitter.split(train_df)

    fold_metrics = {metric: [] for metric in metrics}
    successful_folds = 0

    for train_indices, validation_indices in folds:
        fold_train = train_df.iloc[train_indices]
        fold_validation = train_df.iloc[validation_indices]

        try:
            processed_train, processed_validation, _ = execute_preprocessing_split(
                fold_train, fold_validation, raw_plan, ml_plan, target
            )
            model, X_validation, y_validation = execute_model_pre_split(
                processed_train,
                processed_validation,
                target,
                model_name,
                problem_type,
                CLASSIFICATION_MODELS,
                REGRESSION_MODELS,
            )
            scores = execute_metrics(
                model,
                X_validation,
                y_validation,
                problem_type,
                metrics,
                CLASSIFICATION_METRICS,
                REGRESSION_METRICS,
            )
        except Exception:
            continue

        if not scores:
            continue

        successful_folds += 1
        for metric, value in scores.items():
            fold_metrics.setdefault(metric, []).append(float(value))

    means = {
        metric: float(np.mean(values))
        for metric, values in fold_metrics.items()
        if values
    }
    standard_deviations = {
        metric: float(np.std(values))
        for metric, values in fold_metrics.items()
        if values
    }
    return means, standard_deviations, successful_folds


def _show_preprocessing(df, processed_df):
    st.success("AI preprocessing completed.")

    col1, col2 = st.columns(2)
    col1.metric("Original Rows", df.shape[0])
    col2.metric("Processed Rows", processed_df.shape[0])
    col1.metric("Original Columns", df.shape[1])
    col2.metric("Processed Columns", processed_df.shape[1])

    with st.expander("Processed Dataset Details"):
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


def render(df, target):
    st.header("Train & Evaluate")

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
        format_func=lambda m: f"{m} (Recommended)" if m in recommended_models else m,
        key=f"model_select_{problem_type}_{'|'.join(recommended_models)}",
    )

    st.caption(
        "Models marked (Recommended) are suggested by the AI and pre-selected. "
        "Remove any you don't want, or add other models from the list. If you "
        "clear the list, all recommended models are trained."
    )

    compare_baseline = st.checkbox(
        "Also train on the raw data to compare accuracy before vs after "
        "preprocessing",
        value=True,
        key="compare_baseline",
    )

    st.divider()

    if not st.button("Train Selected Models", type="primary"):
        return

    models_to_train = selected_models or list(recommended_models)

    if not selected_models:
        st.info("No models selected, so all AI-recommended models will be trained.")

    try:
        y = df[target]
        is_classification = problem_type == "classification" or (target in df.columns and (df[target].dtype == "object" or str(df[target].dtype) in ("category", "bool") or df[target].nunique() <= 10))
        if is_classification:
            counts = y.value_counts()
            if counts.min() >= 2:
                train_df, test_df = train_test_split(df, test_size=0.20, random_state=42, stratify=y)
            else:
                train_df, test_df = train_test_split(df, test_size=0.20, random_state=42)
        else:
            train_df, test_df = train_test_split(df, test_size=0.20, random_state=42)

        with st.spinner("Executing AI preprocessing (with train/test split to prevent data leakage)..."):
            processed_train, processed_test, zero_columns = execute_preprocessing_split(
                train_df, test_df, raw_plan, ml_plan, target
            )

        processed_df = pd.concat([processed_train, processed_test], axis=0)
        st.session_state.processed_df = processed_df

        _show_preprocessing(df, processed_df)

        report = build_preprocessing_report(
            df, train_df, processed_train, ml_plan, target, zero_columns
        )

        st.session_state.preprocessing_report = report

        with st.expander("Preprocessing Report", expanded=True):
            st.markdown(report)

        baseline_train = None
        baseline_test = None

        if compare_baseline:
            feature_columns = [c for c in train_df.select_dtypes(include="number").columns if c != target]
            ignored = [c for c in train_df.columns if c != target and c not in feature_columns]
            if feature_columns:
                baseline_train = train_df[feature_columns + [target]].copy()
                baseline_test = test_df[feature_columns + [target]].copy()
                for col in feature_columns:
                    median_val = train_df[col].median()
                    baseline_train[col] = baseline_train[col].fillna(median_val)
                    baseline_test[col] = baseline_test[col].fillna(median_val)
                dropped_rows = 0
            else:
                baseline_train, baseline_test, ignored, dropped_rows = None, None, [], 0

            if baseline_train is None or baseline_train.empty:
                st.info("Baseline comparison skipped: no numeric feature columns in the raw data.")
            else:
                note = (
                    "**Before** = the same models on the raw numeric columns "
                    f"({baseline_train.shape[1] - 1} features)"
                )
                if ignored:
                    note += f", ignoring {len(ignored)} non-numeric column(s)"
                
                note += ", with training medians used to impute missing values (no rows dropped)"
                st.caption(note + ". **After** = the AI-preprocessed data on the exact same test indices.")

        st.subheader("Model Results")

        # Clear old results so only this run is kept
        st.session_state.training_results = {}
        st.session_state.best_model_name = None

        metric_registry = (
            CLASSIFICATION_METRICS
            if problem_type == "classification"
            else REGRESSION_METRICS
        )
        evaluation_metrics = ml_plan.get("metrics", [])
        if isinstance(evaluation_metrics, str):
            evaluation_metrics = [evaluation_metrics]
        if not evaluation_metrics:
            evaluation_metrics = list(metric_registry)

        preferred_metric = "f1_score" if problem_type == "classification" else "rmse"
        selection_metric = (
            preferred_metric
            if preferred_metric in evaluation_metrics
            else evaluation_metrics[0]
        )

        for model_idx, model_name in enumerate(models_to_train):
            if model_idx > 0:
                st.divider()
            st.subheader(model_name)

            try:
                with st.spinner(f"Training {model_name}..."):
                    cv_metrics, cv_std_metrics, cv_folds = _cross_validate_model(
                        train_df,
                        raw_plan,
                        ml_plan,
                        target,
                        model_name,
                        problem_type,
                        evaluation_metrics,
                    )
                    model, X_test, y_test = execute_model_pre_split(
                        processed_train,
                        processed_test,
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
                        evaluation_metrics,
                        CLASSIFICATION_METRICS,
                        REGRESSION_METRICS,
                    )

                baseline_metrics = None
                baseline_error = None

                if baseline_train is not None and baseline_test is not None and not baseline_train.empty and not baseline_test.empty:
                    try:
                        with st.spinner(f"Training {model_name} on raw data..."):
                            b_model, b_X_test, b_y_test = execute_model_pre_split(
                                baseline_train,
                                baseline_test,
                                target,
                                model_name,
                                problem_type,
                                CLASSIFICATION_MODELS,
                                REGRESSION_MODELS,
                            )
                            baseline_metrics = execute_metrics(
                                b_model,
                                b_X_test,
                                b_y_test,
                                problem_type,
                                evaluation_metrics,
                                CLASSIFICATION_METRICS,
                                REGRESSION_METRICS,
                            )
                    except Exception as baseline_exc:
                        baseline_error = str(baseline_exc)

                st.session_state.training_results[model_name] = {
                    "model": model,
                    "X_test": X_test,
                    "y_test": y_test,
                    "metrics": metrics,
                    "cv_metrics": cv_metrics,
                    "cv_std_metrics": cv_std_metrics,
                    "cv_folds": cv_folds,
                    "selection_metric": selection_metric,
                    "baseline_metrics": baseline_metrics,
                }

                st.success(f"{model_name} trained successfully.")
                if cv_metrics:
                    st.caption(
                        f"Training cross-validation ({cv_folds} folds), mean scores"
                    )
                    _show_metrics(cv_metrics)
                else:
                    st.warning(
                        f"Training cross-validation could not score {model_name}. "
                        "The held-out test scores are shown below for evaluation only."
                    )
                st.caption("Held-out test metrics")
                _show_metrics(metrics)

                import io
                import joblib
                model_buffer = io.BytesIO()
                joblib.dump(model, model_buffer)
                model_buffer.seek(0)
                safe_model_filename = model_name.lower().replace(" ", "_") + ".joblib"
                st.download_button(
                    label=f"Download {model_name} (.joblib)",
                    data=model_buffer,
                    file_name=safe_model_filename,
                    mime="application/octet-stream",
                    key=f"download_{safe_model_filename}_{id(model)}"
                )

                if baseline_error:
                    st.caption(f"Raw-data baseline failed for this model: {baseline_error}")

                st.write(f"Training rows: {len(processed_train)}")
                st.write(f"Testing rows: {len(processed_test)}")

            except Exception as model_error:
                st.error(f"{model_name} failed: {model_error}")
                st.exception(model_error)

        scored_models = [
            (name, result["cv_metrics"][selection_metric])
            for name, result in st.session_state.training_results.items()
            if selection_metric in result.get("cv_metrics", {})
        ]
        if scored_models:
            best_model_name, best_score = (
                min(scored_models, key=lambda item: item[1])
                if lower_is_better(selection_metric)
                else max(scored_models, key=lambda item: item[1])
            )
            st.session_state.best_model_name = best_model_name
            st.success(
                f"Best model by training cross-validation ({selection_metric}) "
                f"is {best_model_name} with a mean score of {best_score:.4f}."
            )


        table = before_after_table(st.session_state.training_results)

        if table is not None:
            st.divider()
            st.subheader("Before vs After Preprocessing")
            st.dataframe(table, width="stretch", hide_index=True)
            st.caption(
                "Test sets are evaluated on the exact same test indices for a "
                "fair apples-to-apples comparison."
            )

    except Exception as pipeline_error:
        st.error(f"ML pipeline failed: {pipeline_error}")
        st.exception(pipeline_error)
