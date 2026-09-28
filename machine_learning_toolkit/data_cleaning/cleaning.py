from .duplicates import remove_duplicates

from .missing_values import (
    fill_numeric_mean,
    fill_numeric_median,
    fill_categorical_mode
)

from .outliers import remove_outliers_iqr

def clean_data(df, cleaning_plan=None):

    df = df.copy()

    report = {
        "duplicates_removed": 0,
        "missing_values_filled": {},
        "outliers_removed": {}
    }

    df, removed = remove_duplicates(df)

    report["duplicates_removed"] = removed

    if cleaning_plan is None:
        return df, report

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

            if operation == "mean":

                df = fill_numeric_mean(
                    df,
                    columns
                )

            elif operation == "median":

                df = fill_numeric_median(
                    df,
                    columns
                )

            elif operation == "mode":

                df = fill_categorical_mode(
                    df,
                    columns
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

            if operation == "remove_iqr":

                before = len(df)

                df = remove_outliers_iqr(
                    df,
                    columns
                )

                removed = before - len(df)

                for column in columns:

                    report[
                        "outliers_removed"
                    ][column] = removed

    return df, report