from .registry import DATA_CLEANING_REGISTRY


def execute_data_cleaning(df, cleaning_plan):
    """
    Execute the cleaning operations recommended by the AI agent.

    The AI plan contains:

    data_cleaning:
        missing_values:
            required: bool
            actions: [...]

        outlier_handling:
            required: bool
            actions: [...]
    """

    df = df.copy()

    before = len(df)

    df = df.drop_duplicates()

    after = len(df)

    print(
        f"[Cleaning] Removed {before - after} duplicate rows."
    )


    missing_plan = cleaning_plan.get(
        "missing_values",
        {}
    )

    if missing_plan.get("required", False):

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

            if operation not in DATA_CLEANING_REGISTRY:

                raise ValueError(
                    f"Unsupported cleaning operation: "
                    f"{operation}"
                )

            function = DATA_CLEANING_REGISTRY[
                operation
            ]


            for column in columns:

                if column not in df.columns:
                    raise ValueError(
                        f"Column '{column}' "
                        f"does not exist."
                    )

                df = function(
                    df,
                    column
                )

    outlier_plan = cleaning_plan.get(
        "outlier_handling",
        {}
    )

    if outlier_plan.get("required", False):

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

            if operation not in DATA_CLEANING_REGISTRY:

                raise ValueError(
                    f"Unsupported outlier operation: "
                    f"{operation}"
                )

            function = DATA_CLEANING_REGISTRY[
                operation
            ]

            for column in columns:

                if column not in df.columns:
                    raise ValueError(
                        f"Column '{column}' "
                        f"does not exist."
                    )

                df = function(
                    df,
                    column
                )

    return df