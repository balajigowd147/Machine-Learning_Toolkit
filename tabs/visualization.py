import pandas as pd
import streamlit as st

from machine_learning_toolkit.visualization.registry import PLOT_REGISTRY
from machine_learning_toolkit.executor import execute_visualization


NUMERIC_SINGLE = {"histogram", "kde", "boxplot", "violin", "qq_plot", "ecdf"}
CATEGORICAL_SINGLE = {"countplot", "pie"}


def _in_registry(name):
    try:
        return name in PLOT_REGISTRY
    except Exception:
        return False


def _expand_viz(df, viz):
    """If a single-column plot has no 'column', fill it from the other
    fields the AI used (columns / y_column / x_column / ...). One plot is
    made per usable column."""

    viz_type = str(viz.get("type", "")).lower()

    # "boxplot"/"violin" with a category and a value column really means
    # the grouped version (category_boxplot / category_violin)
    if (
        viz_type in ("boxplot", "violin")
        and viz.get("category_column")
        and viz.get("value_column")
    ):
        grouped_type = f"category_{viz_type}"

        if _in_registry(grouped_type):
            return [{**viz, "type": grouped_type}]

    if viz.get("column") or viz_type not in (NUMERIC_SINGLE | CATEGORICAL_SINGLE):
        return [viz]

    candidates = []

    columns = viz.get("columns")

    if isinstance(columns, list):
        candidates += columns
    elif isinstance(columns, str):
        candidates.append(columns)

    for key in ("value_column", "y_column", "x_column", "feature", "variable"):
        if viz.get(key):
            candidates.append(viz[key])

    usable = []

    for name in dict.fromkeys(candidates):

        if name not in df.columns:
            continue

        if viz_type in NUMERIC_SINGLE and not pd.api.types.is_numeric_dtype(df[name]):
            continue

        usable.append(name)

    if not usable:
        return [viz]

    return [{**viz, "column": name} for name in usable]


def render(df):
    st.header("Recommended Visualizations")

    ml_plan = st.session_state.ml_plan

    if not ml_plan:
        st.info("Run AI Analysis first.")
        return

    visualizations = ml_plan.get("visualizations", [])

    if not visualizations:
        st.info("No visualizations were recommended.")
        return

    labels = [
        ("column", "Column"),
        ("columns", "Columns"),
        ("x_column", "X"),
        ("y_column", "Y"),
        ("category_column", "Category"),
        ("value_column", "Value"),
    ]

    for index, viz in enumerate(visualizations):
        if index > 0:
            st.divider()
        st.subheader(f"{index + 1}. {viz.get('type')}")

        for key, label in labels:
            value = viz.get(key)

            if value:
                if isinstance(value, list):
                    value = ", ".join(str(v) for v in value)

                st.write(f"**{label}:** {value}")

        if viz.get("reason"):
            with st.expander("Why this visualization?"):
                st.write(viz.get("reason"))

        if st.button("Generate Plot", key=f"generate_plot_{index}"):

            for plot_viz in _expand_viz(df, viz):
                try:
                    fig = execute_visualization(df, plot_viz, PLOT_REGISTRY)
                    st.pyplot(fig)

                except Exception as e:
                    st.error(f"Could not generate plot: {e}")
                    st.caption("The AI's plan entry for this plot was:")
                    st.json(plot_viz)
                    st.exception(e)