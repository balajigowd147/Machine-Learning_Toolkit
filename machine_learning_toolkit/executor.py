from sklearn.model_selection import train_test_split

from .data_cleaning.registry import DATA_CLEANING_REGISTRY

from .feature_engineering.registry import (
    FEATURE_ENGINEERING_REGISTRY
)

from .models.registry import (
    CLASSIFICATION_MODELS,
    REGRESSION_MODELS
)

from .visualization.registry import PLOT_REGISTRY

from .model_validation.registry import (
    CLASSIFICATION_METRICS,
    REGRESSION_METRICS
)

def execute_data_cleaning(
    df,
    cleaning_plan
):
    """
    Execute AI-recommended data cleaning operations.
    """

    result = df.copy()

    if not cleaning_plan:
        return result

    duplicate_plan = cleaning_plan.get(
        "duplicates",
        {}
    )

    if duplicate_plan.get(
        "required",
        False
    ):

        before = len(result)

        result = result.drop_duplicates()

        after = len(result)

        print(
            f"[Cleaning] Removed "
            f"{before - after} duplicate rows."
        )

    missing_plan = cleaning_plan.get(
        "missing_values",
        {}
    )

    if missing_plan.get(
        "required",
        False
    ):

        for action in missing_plan.get(
            "actions",
            []
        ):

            operation = action.get(
                "operation"
            )

            columns = action.get(
                "columns",
                []
            )

            if isinstance(
                columns,
                str
            ):
                columns = [columns]

            if operation not in DATA_CLEANING_REGISTRY:

                raise ValueError(
                    f"Unsupported cleaning "
                    f"operation: {operation}"
                )

            function = DATA_CLEANING_REGISTRY[
                operation
            ]

            for column in columns:

                if column not in result.columns:

                    raise ValueError(
                        f"Column '{column}' "
                        f"not found."
                    )

                result = function(
                    result,
                    column
                )

    outlier_plan = cleaning_plan.get(
        "outlier_handling",
        {}
    )

    if outlier_plan.get(
        "required",
        False
    ):

        for action in outlier_plan.get(
            "actions",
            []
        ):

            operation = action.get(
                "operation"
            )

            columns = action.get(
                "columns",
                []
            )

            if isinstance(
                columns,
                str
            ):
                columns = [columns]

            if operation not in DATA_CLEANING_REGISTRY:

                raise ValueError(
                    f"Unsupported outlier "
                    f"operation: {operation}"
                )

            function = DATA_CLEANING_REGISTRY[
                operation
            ]

            for column in columns:

                if column not in result.columns:

                    raise ValueError(
                        f"Column '{column}' "
                        f"not found."
                    )

                result = function(
                    result,
                    column
                )

    return result

def execute_feature_removal(
    df,
    removal_plan
):
    """
    Remove AI-recommended columns.
    """

    result = df.copy()

    if not removal_plan:
        return result

    columns_to_remove = []

    for item in removal_plan:

        if isinstance(
            item,
            str
        ):

            columns_to_remove.append(
                item
            )

        elif isinstance(
            item,
            dict
        ):

            columns_to_remove.extend(
                item.get(
                    "columns",
                    []
                )
            )

    # Remove duplicates
    columns_to_remove = list(
        dict.fromkeys(
            columns_to_remove
        )
    )

    existing_columns = [
        column
        for column in columns_to_remove
        if column in result.columns
    ]

    if existing_columns:

        print(
            f"[Feature Removal] Removing: "
            f"{existing_columns}"
        )

        result = result.drop(
            columns=existing_columns
        )

    return result

def execute_feature_engineering(
    df,
    feature_plan
):

    result = df.copy()

    if not feature_plan:
        return result

    for action in feature_plan:

        operation = action.get(
            "operation"
        )

        columns = action.get(
            "columns",
            []
        )

        if isinstance(
            columns,
            str
        ):

            columns = [columns]


        if operation not in FEATURE_ENGINEERING_REGISTRY:

            raise ValueError(
                f"Unsupported feature engineering "
                f"operation: {operation}"
            )

        function = FEATURE_ENGINEERING_REGISTRY[
            operation
        ]

        print(
            f"[Feature Engineering] "
            f"{operation} -> {columns}"
        )


        if operation in {

            "label_encoding",

            "one_hot_encoding",

            "ordinal_encoding",

            "frequency_encoding",

            "standard_scaling",

            "minmax_scaling",

            "robust_scaling",

            "maxabs_scaling",

            "log_transformation",

            "sqrt_transformation",

            "yeo_johnson",

            "quantile_transformation",

            "equal_width_binning",

            "quantile_binning",

        }:

            result = function(
                result,
                columns
            )

        elif operation == "date_features":

            for column in columns:

                if column not in result.columns:

                    continue

                result = function(
                    result,
                    column
                )

        elif operation == "text_length_features":

            for column in columns:

                if column not in result.columns:

                    continue

                result = function(
                    result,
                    column
                )

        else:

            raise ValueError(
                f"No execution rule for "
                f"operation: {operation}"
            )

    return result


def execute_preprocessing(
    df,
    plan,
    feature_registry=None
):

    result = df.copy()

    

    result = execute_data_cleaning(
        result,
        plan.get(
            "data_cleaning",
            {}
        )
    )


    result = execute_feature_removal(
        result,
        plan.get(
            "feature_removal",
            []
        )
    )

    result = execute_feature_engineering(
        result,
        plan.get(
            "feature_engineering",
            []
        )
    )

    return result


def execute_visualization(
    df,
    visualization,
    plot_registry=None
):
    """
    Execute one AI-recommended visualization.
    """

    registry = (
        plot_registry
        if plot_registry is not None
        else PLOT_REGISTRY
    )

    viz_type = visualization.get(
        "type"
    )

    if viz_type not in registry:

        raise ValueError(
            f"Visualization '{viz_type}' "
            f"not found."
        )

    function = registry[
        viz_type
    ]

    if viz_type in {
        "scatter_plot",
        "regression_plot",
        "hexbin"
    }:

        return function(
            df,
            visualization["x_column"],
            visualization["y_column"]
        )

    if viz_type in {
        "category_boxplot",
        "category_violin",
        "category_bar",
        "strip_plot"
    }:

        category_column = visualization.get(
            "category_column",
            visualization.get(
                "x_column"
            )
        )

        value_column = visualization.get(
            "value_column",
            visualization.get(
                "y_column"
            )
        )

        return function(
            df,
            category_column,
            value_column
        )

    if viz_type == "pairplot":

        columns = visualization.get(
            "columns"
        )

        if columns:

            return function(
                df,
                columns
            )

        return function(
            df
        )

    if viz_type in {
        "correlation_heatmap",
        "missing_values",
        "missing_heatmap"
    }:

        return function(
            df
        )

    column = visualization.get(
        "column"
    )

    if column:

        return function(
            df,
            column
        )

    return function(
        df
    )

def execute_model(
    df,
    target,
    model_name,
    problem_type,
    classification_models=None,
    regression_models=None
):
    if target not in df.columns:

        raise ValueError(
            f"Target column '{target}' "
            f"does not exist."
        )

    classification_registry = (
        classification_models
        if classification_models is not None
        else CLASSIFICATION_MODELS
    )

    regression_registry = (
        regression_models
        if regression_models is not None
        else REGRESSION_MODELS
    )

    if problem_type == "classification":

        registry = (
            classification_registry
        )

    elif problem_type == "regression":

        registry = (
            regression_registry
        )

    else:

        raise ValueError(
            f"Unsupported problem type: "
            f"{problem_type}"
        )

    if model_name not in registry:

        raise ValueError(
            f"Model '{model_name}' "
            f"is not available for "
            f"{problem_type}."
        )

    train_model = registry[
        model_name
    ]

    X = df.drop(
        columns=[target]
    )

    y = df[target]

    non_numeric_columns = (
        X.select_dtypes(
            include=[
                "object",
                "category"
            ]
        ).columns.tolist()
    )

    if non_numeric_columns:

        raise ValueError(
            "Non-numeric columns remain "
            "after preprocessing: "
            f"{non_numeric_columns}. "
            "These columns must be encoded "
            "before model training."
        )

    if problem_type == "classification":

        X_train, X_test, y_train, y_test = (
            train_test_split(
                X,
                y,
                test_size=0.20,
                random_state=42,
                stratify=y
            )
        )

    else:

        X_train, X_test, y_train, y_test = (
            train_test_split(
                X,
                y,
                test_size=0.20,
                random_state=42
            )
        )


    model = train_model(
        X_train,
        y_train
    )

    return (
        model,
        X_test,
        y_test
    )


def execute_metrics(
    model,
    X_test,
    y_test,
    problem_type,
    metrics,
    classification_metrics=None,
    regression_metrics=None
):

    if problem_type == "classification":

        registry = (
            classification_metrics
            if classification_metrics is not None
            else CLASSIFICATION_METRICS
        )

    elif problem_type == "regression":

        registry = (
            regression_metrics
            if regression_metrics is not None
            else REGRESSION_METRICS
        )

    else:

        raise ValueError(
            f"Unsupported problem type: "
            f"{problem_type}"
        )

    if not metrics:

        metrics = list(registry.keys())

    if isinstance(metrics, str):

        metrics = [metrics]

    y_pred = model.predict(X_test)

    results = {}

    for metric_name in metrics:

        if metric_name not in registry:

            print(
                f"[Metrics] Skipping unsupported "
                f"metric: {metric_name}"
            )

            continue

        metric_function = registry[
            metric_name
        ]

        if not callable(metric_function):

            raise TypeError(
                f"Metric '{metric_name}' is not callable. "
                f"Found: {type(metric_function)}"
            )

        value = metric_function(
            y_test,
            y_pred
        )

        results[
            metric_name
        ] = value

        print(
            f"[Metrics] "
            f"{metric_name}: "
            f"{value}"
        )

    return results