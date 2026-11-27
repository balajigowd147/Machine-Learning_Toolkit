from .registry import PLOT_REGISTRY


def execute_visualization(
    df,
    recommendation
):
    """
    Execute one visualization recommended
    by the AI agent.
    """

    plot_type = recommendation.get(
        "type"
    )

    if plot_type not in PLOT_REGISTRY:

        raise ValueError(
            f"Unsupported visualization: "
            f"{plot_type}"
        )

    plot_function = PLOT_REGISTRY[
        plot_type
    ]

    one_column_plots = {
        "histogram",
        "kde",
        "boxplot",
        "violin",
        "qq_plot",
        "ecdf",
        "countplot",
        "pie",
        "missing_values",
        "missing_heatmap",
    }

    if plot_type in one_column_plots:

        column = recommendation.get(
            "column"
        )

        if column not in df.columns:

            raise ValueError(
                f"Column '{column}' "
                f"does not exist."
            )

        return plot_function(
            df,
            column
        )


    two_column_plots = {
        "scatter_plot",
        "regression_plot",
        "hexbin",
        "category_boxplot",
        "category_violin",
        "category_bar",
        "strip_plot",
        "grouped_count",
        "crosstab_heatmap",
    }

    if plot_type in two_column_plots:

        x_column = recommendation.get(
            "x_column"
        )

        y_column = recommendation.get(
            "y_column"
        )

        if x_column not in df.columns:

            raise ValueError(
                f"Column '{x_column}' "
                f"does not exist."
            )

        if y_column not in df.columns:

            raise ValueError(
                f"Column '{y_column}' "
                f"does not exist."
            )

        return plot_function(
            df,
            x_column,
            y_column
        )

    dataframe_plots = {
        "correlation_heatmap",
        "pairplot",
    }

    if plot_type in dataframe_plots:

        return plot_function(df)

    if plot_type == "time_series":

        x_column = recommendation.get(
            "x_column"
        )

        y_column = recommendation.get(
            "y_column"
        )

        return plot_function(
            df,
            x_column,
            y_column
        )

    if plot_type == "before_after_scaling":

        column = recommendation.get(
            "column"
        )

        return plot_function(
            df,
            column
        )

    raise ValueError(
        f"No execution rule for "
        f"visualization: {plot_type}"
    )