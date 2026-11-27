from .registry import FEATURE_ENGINEERING_REGISTRY


from .registry import FEATURE_ENGINEERING_REGISTRY


def execute_feature_engineering(
    df,
    feature_plan
):
    df = df.copy()

    for action in feature_plan:

        operation = action.get(
            "operation"
        )

        columns = action.get(
            "columns",
            []
        )

        if isinstance(columns, str):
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

            df = function(
                df,
                columns
            )

        elif operation == "date_features":

            for column in columns:

                df = function(
                    df,
                    column
                )

        elif operation == "text_length_features":

            for column in columns:

                df = function(
                    df,
                    column
                )

        else:

            raise ValueError(
                f"No execution rule for "
                f"operation: {operation}"
            )

    return df