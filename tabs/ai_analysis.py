import streamlit as st

from tabs.utils import zero_column_names, sanitize_plan
from analyzer import analyze_dataset
from agent import ask_agent, extract_json_from_response, extract_ml_plan

from machine_learning_toolkit.models.registry import (
    CLASSIFICATION_MODELS,
    REGRESSION_MODELS,
)
from machine_learning_toolkit.model_validation.registry import (
    REGRESSION_METRICS,
    CLASSIFICATION_METRICS,
)

def _apply_fallback(ml_plan, df, target):
    if ml_plan and ml_plan.get("models"):
        return ml_plan, False

    ml_plan = dict(ml_plan or {})
    target_series = df[target]

    is_classification = (
        target_series.dtype == "object"
        or str(target_series.dtype) in ("category", "bool")
        or target_series.nunique() <= 10
    )

    if is_classification:
        default_type = "classification"
        wanted = ["Logistic Regression", "Random Forest"]
        model_registry = CLASSIFICATION_MODELS
        metric_registry = CLASSIFICATION_METRICS
    else:
        default_type = "regression"
        wanted = ["Linear Regression", "Random Forest"]
        model_registry = REGRESSION_MODELS
        metric_registry = REGRESSION_METRICS

    models = [m for m in wanted if m in model_registry]

    if not models:
        models = list(model_registry.keys())[:2]

    ml_plan["models"] = models

    if not ml_plan.get("metrics"):
        ml_plan["metrics"] = list(metric_registry.keys())[:4]

    problem = dict(ml_plan.get("problem") or {})
    problem.setdefault("type", default_type)
    problem.setdefault("target", target)
    ml_plan["problem"] = problem

    return ml_plan, True

def _show_actions(cleaning, key, empty_text):
    section = cleaning.get(key, {})

    if section.get("required", False):
        for action in section.get("actions", []):
            st.write(
                f"**{action.get('operation')}:** "
                f"{', '.join(action.get('columns', []))}"
            )
    else:
        st.write(empty_text)


def _show_plan(ml_plan):
    st.divider()
    st.subheader("Recommended ML Plan")

    # Problem
    problem = ml_plan.get("problem", {})
    st.markdown("### Problem")
    st.write(f"**Type:** {problem.get('type')}")
    st.write(f"**Target:** {problem.get('target')}")

    if problem.get("classes"):
        st.write(f"**Classes:** {problem.get('classes')}")

    # Data cleaning
    st.markdown("### Data Cleaning")
    cleaning = ml_plan.get("data_cleaning", {})

    if cleaning.get("duplicates", {}).get("required", False):
        st.write("Duplicate rows will be removed.")
    else:
        st.write("No duplicate-row removal recommended.")

    _show_actions(cleaning, "missing_values", "No missing-value treatment recommended.")
    _show_actions(cleaning, "outlier_handling", "No outlier treatment recommended.")

    zero_columns = zero_column_names(ml_plan)

    if zero_columns:
        st.write(
            "**Zeros treated as missing (median fill):** "
            f"{', '.join(zero_columns)}"
        )

    # Feature engineering
    st.markdown("### Feature Engineering")
    feature_engineering = ml_plan.get("feature_engineering", [])

    if feature_engineering:
        for action in feature_engineering:
            st.write(
                f"**{action.get('operation')}:** "
                f"{', '.join(action.get('columns', []))}"
            )
    else:
        st.write("No feature engineering recommended.")

    # Feature removal
    st.markdown("### Feature Removal")
    removed_columns = []

    for item in ml_plan.get("feature_removal", []):
        if isinstance(item, str):
            removed_columns.append(item)
        elif isinstance(item, dict):
            removed_columns.extend(item.get("columns", []))

    if removed_columns:
        st.write(", ".join(removed_columns))
    else:
        st.write("No feature removal recommended.")

    # Models
    st.markdown("### Recommended Models")
    models = ml_plan.get("models", [])

    if models:
        for model in models:
            st.write(f"- {model}")
    else:
        st.write("No models recommended.")

    # Metrics
    st.markdown("### Evaluation Metrics")
    metrics = ml_plan.get("metrics", [])

    if metrics:
        st.write(", ".join(metrics))
    else:
        st.write("No metrics recommended.")

def render(df, target):
    st.header("AI Analysis")

    st.write(
        """
        The AI agent analyzes the uploaded dataset and
        recommends data cleaning, feature engineering,
        visualizations, machine-learning models and
        evaluation metrics.
        """
    )

    if st.button("Analyze Dataset", type="primary"):
        try:
            used_fallback = False

            with st.spinner("Analyzing dataset with AI..."):
                profile = analyze_dataset(df, target)
                st.session_state.dataset_profile = profile
                # Retry with validation feedback (up to 3 total attempts)
                last_error = None
                result = None
                ml_plan = None
                plan_succeeded = False

                from plan_schema import validate_ml_plan

                for attempt in range(1, 4):
                    result = ask_agent(profile, validation_error=last_error)

                    try:
                        plan = extract_json_from_response(result)
                        candidate_plan = extract_ml_plan(plan, df=df)
                        candidate_plan = sanitize_plan(candidate_plan)
                        validate_ml_plan(candidate_plan, df=df)
                        ml_plan = candidate_plan
                        plan_succeeded = True
                        break

                    except Exception as err:
                        last_error = str(err)
                        with st.expander(f"Show raw model response (attempt {attempt})", expanded=False):
                            st.code(result)

                        if attempt < 3:
                            st.warning(
                                f"Attempt {attempt} failed validation ({err}). Retrying with feedback..."
                            )

                if not plan_succeeded:
                    st.warning(
                        f"AI plan validation failed after 3 attempts ({last_error}), using default fallback plan."
                    )
                    ml_plan = {}

                ml_plan, used_fallback = _apply_fallback(ml_plan, df, target)
                ml_plan = sanitize_plan(ml_plan)

                st.session_state.ai_result = result
                st.session_state.ml_plan = ml_plan
                # Executor receives the SAME normalized plan that is displayed
                st.session_state.raw_plan = ml_plan
                st.session_state.processed_df = None
                st.session_state.training_results = {}

            if used_fallback:
                st.warning("AI returned an incomplete plan, using default models.")

            st.success("AI analysis completed successfully!")

        except Exception as e:
            st.error(f"AI analysis failed: {e}")
            st.exception(e)

    if not st.session_state.ai_result:
        return

    result = st.session_state.ai_result

    if "JSON_PLAN_START" in result:
        natural_language = result.split("JSON_PLAN_START", 1)[0]
    else:
        json_start = result.find("{")
        natural_language = result[:json_start] if json_start != -1 else result

    natural_language = natural_language.strip()
    if "SECTION 2:" in natural_language:
        natural_language = natural_language.split("SECTION 2:", 1)[0].strip()
    if "SECTION 1:" in natural_language:
        natural_language = natural_language.rsplit("SECTION 1:", 1)[1].strip()
    elif "SECTION 1" in natural_language:
        natural_language = natural_language.rsplit("SECTION 1", 1)[1].lstrip(": \n").strip()

    if natural_language:
        st.subheader("Analysis Summary")
        st.markdown(natural_language)

    if st.session_state.ml_plan:
        _show_plan(st.session_state.ml_plan)

    with st.expander("Show raw model response", expanded=False):
        st.code(result)